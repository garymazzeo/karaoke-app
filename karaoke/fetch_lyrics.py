"""Fetch time-synced or plain lyrics from LRCLIB."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from karaoke.util import USER_AGENT, read_json, write_json

LRCLIB_SEARCH = "https://lrclib.net/api/search"
LRC_LINE_RE = re.compile(
    r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)"
)


def _http_get_json(url: str) -> Any:
    req = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
    import json

    return json.loads(body)


def parse_synced_lrc(synced: str) -> list[dict]:
    """Parse LRC synced lyrics into [{text, start}, ...]."""
    lines: list[dict] = []
    for raw in (synced or "").splitlines():
        m = LRC_LINE_RE.match(raw.strip())
        if not m:
            continue
        minutes = int(m.group(1))
        seconds = int(m.group(2))
        frac = m.group(3) or "0"
        # LRC fractions are centiseconds (2 digits) or milliseconds (3)
        if len(frac) == 1:
            frac_s = int(frac) / 10.0
        elif len(frac) == 2:
            frac_s = int(frac) / 100.0
        else:
            frac_s = int(frac.ljust(3, "0")[:3]) / 1000.0
        text = (m.group(4) or "").strip()
        if not text:
            continue
        start = minutes * 60 + seconds + frac_s
        lines.append({"text": text, "start": start})
    return lines


def parse_plain_lyrics(plain: str) -> list[dict]:
    lines: list[dict] = []
    for raw in (plain or "").splitlines():
        text = raw.strip()
        if not text:
            continue
        lines.append({"text": text, "start": None})
    return lines


def _rank_hit(hit: dict, duration_s: float | None) -> tuple:
    """Lower is better. Prefer synced, then closer duration."""
    has_synced = 0 if (hit.get("syncedLyrics") or "").strip() else 1
    has_plain = 0 if (hit.get("plainLyrics") or "").strip() else 1
    if has_synced and has_plain:
        return (2, 9999.0)  # empty
    dur = hit.get("duration")
    if duration_s is not None and isinstance(dur, (int, float)):
        delta = abs(float(dur) - duration_s)
    else:
        delta = 50.0
    return (has_synced, delta if has_synced == 0 else delta + has_plain * 10)


def fetch_lyrics(
    artist: str | None,
    title: str | None,
    *,
    duration_s: float | None = None,
    cache_path: Path | None = None,
) -> dict:
    """
    Fetch lyrics from LRCLIB.

    Returns a dict:
      source: lrclib_synced | lrclib_plain | none
      lines: [{text, start?}, ...]
      meta: optional track info
      skipped: bool when loaded from cache
    """
    if cache_path is not None and cache_path.is_file():
        data = read_json(cache_path)
        data["skipped"] = True
        return data

    artist = (artist or "").strip()
    title = (title or "").strip()
    result: dict = {
        "source": "none",
        "lines": [],
        "meta": {},
        "skipped": False,
    }

    if not artist or not title:
        if cache_path is not None:
            write_json(cache_path, {k: v for k, v in result.items() if k != "skipped"})
        return result

    query = urlencode({"track_name": title, "artist_name": artist})
    url = f"{LRCLIB_SEARCH}?{query}"
    try:
        hits = _http_get_json(url)
    except Exception as exc:
        result["error"] = str(exc)
        if cache_path is not None:
            write_json(cache_path, {k: v for k, v in result.items() if k != "skipped"})
        return result

    if not isinstance(hits, list) or not hits:
        if cache_path is not None:
            write_json(cache_path, {k: v for k, v in result.items() if k != "skipped"})
        return result

    ranked = sorted(hits, key=lambda h: _rank_hit(h, duration_s))
    best = ranked[0]
    synced = (best.get("syncedLyrics") or "").strip()
    plain = (best.get("plainLyrics") or "").strip()

    meta = {
        "id": best.get("id"),
        "trackName": best.get("trackName"),
        "artistName": best.get("artistName"),
        "albumName": best.get("albumName"),
        "duration": best.get("duration"),
    }

    if synced:
        lines = parse_synced_lrc(synced)
        if lines:
            result = {
                "source": "lrclib_synced",
                "lines": lines,
                "meta": meta,
                "raw_synced": synced,
                "skipped": False,
            }
    if result["source"] == "none" and plain:
        lines = parse_plain_lyrics(plain)
        if lines:
            result = {
                "source": "lrclib_plain",
                "lines": lines,
                "meta": meta,
                "raw_plain": plain,
                "skipped": False,
            }

    if cache_path is not None:
        to_store = {k: v for k, v in result.items() if k != "skipped"}
        write_json(cache_path, to_store)
    return result
