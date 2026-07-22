"""Shared helpers for the karaoke pipeline."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path


USER_AGENT = "karaoke-app/0.1 (https://github.com/gmazzeo/karaoke-app)"


def slugify(name: str) -> str:
    s = re.sub(r"[^\w\s-]", "", name).strip().lower()
    return re.sub(r"[\s_-]+", "-", s)[:80] or "track"


def have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def autodetect_torch_device() -> str:
    try:
        import torch  # type: ignore

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def probe_audio_duration(path: Path) -> float | None:
    """Return duration in seconds, or None if probing fails."""
    path = Path(path)
    if not path.is_file():
        return None

    if have("ffprobe"):
        try:
            r = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            return float(r.stdout.strip())
        except (subprocess.CalledProcessError, ValueError):
            pass

    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(path))
        if info.duration and info.duration > 0:
            return float(info.duration)
    except Exception:
        pass
    return None


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_hex_color(bg: str) -> tuple[int, int, int]:
    """Parse ffmpeg-style color ('black', '0x202830', '#202830') to RGB."""
    named = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "navy": (10, 10, 22),
    }
    key = bg.strip().lower()
    if key in named:
        return named[key]
    s = key
    if s.startswith("0x"):
        s = s[2:]
    elif s.startswith("#"):
        s = s[1:]
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return (0, 0, 0)
