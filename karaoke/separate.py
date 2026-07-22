"""Demucs two-stem vocal / instrumental separation."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def separate(
    input_audio: Path,
    stems_dir: Path,
    *,
    model: str = "htdemucs",
    device: str = "cpu",
) -> dict:
    """
    Split input audio into vocals.wav and no_vocals.wav under stems_dir.
    Skips if both stems already exist.
    """
    input_audio = Path(input_audio)
    stems_dir = Path(stems_dir)
    no_voc = stems_dir / "no_vocals.wav"
    voc = stems_dir / "vocals.wav"
    if no_voc.is_file() and voc.is_file():
        return {"skipped": True, "no_vocals": str(no_voc), "vocals": str(voc)}

    stems_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "demucs",
        "--two-stems=vocals",
        "-n",
        model,
        "-d",
        device,
        "-o",
        str(stems_dir),
        str(input_audio),
    ]
    print(f"  $ {shlex.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)

    model_root = stems_dir / model
    track_dirs = (
        [d for d in model_root.iterdir() if d.is_dir()] if model_root.is_dir() else []
    )
    if not track_dirs:
        raise RuntimeError(f"demucs produced no output under {model_root}")
    src = track_dirs[0]
    if not (src / "no_vocals.wav").is_file() or not (src / "vocals.wav").is_file():
        raise RuntimeError(f"demucs output missing in {src}")
    shutil.move(str(src / "no_vocals.wav"), str(no_voc))
    shutil.move(str(src / "vocals.wav"), str(voc))
    shutil.rmtree(model_root)
    return {"skipped": False, "no_vocals": str(no_voc), "vocals": str(voc)}
