"""Build per-line timing and instrumental-break timeline from aligned words."""

from __future__ import annotations

from pathlib import Path

from karaoke.util import read_json, write_json


def _group_words_by_line_index(words: list[dict]) -> list[list[dict]]:
    buckets: dict[int, list[dict]] = {}
    order: list[int] = []
    for w in words:
        if w.get("start") is None or w.get("end") is None:
            continue
        token = (w.get("word") or "").strip()
        if not token:
            continue
        idx = w.get("line_index")
        if idx is None:
            idx = -1
        idx = int(idx)
        if idx not in buckets:
            buckets[idx] = []
            order.append(idx)
        buckets[idx].append(
            {
                "word": token,
                "start": float(w["start"]),
                "end": float(w["end"]),
            }
        )
    lines: list[list[dict]] = []
    for idx in sorted(order):
        group = buckets[idx]
        if group:
            lines.append(group)
    return lines


def _lines_from_lyric_structure(
    words: list[dict],
    lyric_lines: list[dict],
) -> list[dict]:
    """
    Prefer lyrics line breaks. Attach aligned words by line_index.
    Line start/end come from first/last aligned word.
    """
    by_index: dict[int, list[dict]] = {}
    for w in words:
        if w.get("start") is None or w.get("end") is None:
            continue
        token = (w.get("word") or "").strip()
        if not token:
            continue
        idx = w.get("line_index")
        if idx is None:
            continue
        idx = int(idx)
        by_index.setdefault(idx, []).append(
            {
                "word": token,
                "start": float(w["start"]),
                "end": float(w["end"]),
            }
        )

    result: list[dict] = []
    for i, lyric in enumerate(lyric_lines):
        group = by_index.get(i) or []
        if not group:
            continue
        result.append(
            {
                "text": lyric.get("text") or " ".join(g["word"] for g in group),
                "start": float(group[0]["start"]),
                "end": float(group[-1]["end"]),
                "words": group,
            }
        )
    return result


def _lines_from_words_only(words: list[dict]) -> list[dict]:
    groups = _group_words_by_line_index(words)
    result: list[dict] = []
    for group in groups:
        result.append(
            {
                "text": " ".join(g["word"] for g in group),
                "start": float(group[0]["start"]),
                "end": float(group[-1]["end"]),
                "words": group,
            }
        )
    return result


def build_line_timing(
    aligned: dict,
    lyrics: dict,
    *,
    instrumental_min_gap: float = 3.0,
    cache_path: Path | None = None,
    options: dict | None = None,
) -> dict:
    """
    Build timeline with lyrics lines and instrumental breaks.

    Returns:
      {
        lines: [...],
        blocks: [{type: lyrics|instrumental, ...}],
        intro_pad hint fields omitted here (render computes),
        skipped
      }
    """
    opts = {
        "instrumental_min_gap": instrumental_min_gap,
        **(options or {}),
    }
    if cache_path is not None and cache_path.is_file():
        data = read_json(cache_path)
        saved_opts = data.get("options") or {}
        if saved_opts.get("instrumental_min_gap") == instrumental_min_gap:
            data["skipped"] = True
            return data

    words = aligned.get("words") or []
    source = lyrics.get("source") or "none"
    if source in ("lrclib_synced", "lrclib_plain") and lyrics.get("lines"):
        lines = _lines_from_lyric_structure(words, lyrics["lines"])
    else:
        lines = _lines_from_words_only(words)

    blocks: list[dict] = []
    for i, line in enumerate(lines):
        if blocks and instrumental_min_gap > 0:
            prev = blocks[-1]
            if prev["type"] == "lyrics":
                prev_end = float(prev["end"])
                gap = float(line["start"]) - prev_end
                if gap >= instrumental_min_gap:
                    blocks.append(
                        {
                            "type": "instrumental",
                            "start": prev_end,
                            "end": float(line["start"]),
                        }
                    )
        blocks.append(
            {
                "type": "lyrics",
                "text": line["text"],
                "start": float(line["start"]),
                "end": float(line["end"]),
                "words": line["words"],
            }
        )

    result = {
        "options": opts,
        "align_source": aligned.get("source"),
        "lyrics_source": source,
        "lines": lines,
        "blocks": blocks,
        "skipped": False,
    }
    if cache_path is not None:
        write_json(cache_path, {k: v for k, v in result.items() if k != "skipped"})
    return result
