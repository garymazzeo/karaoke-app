#!/usr/bin/env python3
"""
Local karaoke pipeline CLI.

Stages (each cached on disk; re-runs skip completed steps):
  1. lyrics  - fetch synced/plain lyrics from LRCLIB
  2. demucs  - split input into vocals + instrumental stems
  3. align   - WhisperX forced alignment (or ASR fallback)
  4. timing  - lyric line structure + instrumental breaks
  5. render  - MoviePy word-highlight karaoke MP4

Run `pip install -r requirements.txt` and ensure `ffmpeg` is on PATH.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from karaoke.util import autodetect_torch_device, probe_audio_duration, slugify

DEFAULT_OUT = REPO_ROOT / "out"
STAGES = ("lyrics", "demucs", "align", "timing", "render")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Local karaoke pipeline (LRCLIB -> Demucs -> WhisperX -> MoviePy)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("audio", type=Path, help="Path to input audio file (mp3/flac/m4a/wav/...)")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="Per-track artifacts go to <out-dir>/<slug>/",
    )
    p.add_argument(
        "--demucs-model",
        default="htdemucs",
        help="Demucs model name (htdemucs, htdemucs_ft, mdx_extra, ...)",
    )
    p.add_argument(
        "--whisper-model",
        default="small",
        help="WhisperX / faster-whisper model size (tiny|base|small|medium|large-v3)",
    )
    p.add_argument(
        "--language",
        default=None,
        help="ISO language code for alignment/ASR; default en for lyrics, auto for ASR",
    )
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Torch device for Demucs and WhisperX alignment (ASR uses CPU on MPS)",
    )
    p.add_argument(
        "--compute-type",
        default="float32",
        choices=["int8", "int8_float16", "float16", "float32"],
        help="ASR compute type (on Apple Silicon prefer int8 or float32)",
    )
    p.add_argument("--batch-size", type=int, default=8, help="WhisperX ASR batch size")
    p.add_argument("--video-size", default="1280x720", help="Output frame size, e.g. 1280x720")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--bg",
        default="black",
        help="Background color, e.g. 'black' or '0x202830'",
    )
    p.add_argument("--font", default="Helvetica", help="System font family for lyrics")
    p.add_argument("--font-size", type=int, default=64)
    p.add_argument("--title", default=None, help="Song title (LRCLIB + title card)")
    p.add_argument("--artist", default=None, help="Artist name (LRCLIB + title card)")
    p.add_argument(
        "--prompt",
        action="store_true",
        help="Ask for title and artist on stdin if not set",
    )
    p.add_argument(
        "--title-duration",
        type=float,
        default=5.0,
        help="Seconds to show the title card at the start",
    )
    p.add_argument(
        "--lead-in",
        type=float,
        default=0.45,
        help="Show each lyric line this many seconds before the first sung word",
    )
    p.add_argument(
        "--instrumental-min-gap",
        type=float,
        default=3.0,
        help="If silence between lyric lines exceeds this (seconds), show [Instrumental]",
    )
    p.add_argument(
        "--float-exit",
        type=float,
        default=0.32,
        help="Seconds to keep the finished line on screen after the last word",
    )
    p.add_argument(
        "--skip",
        nargs="*",
        choices=STAGES,
        default=[],
        help="Skip the named stages (assumes their outputs already exist)",
    )
    p.add_argument(
        "--only",
        nargs="*",
        choices=STAGES,
        default=None,
        help="Run only the named stages",
    )
    args = p.parse_args()

    if args.prompt:
        if not args.title:
            args.title = input("Song title: ").strip() or None
        if not args.artist:
            args.artist = input("Artist: ").strip() or None

    if not args.audio.is_file():
        print(f"Input not found: {args.audio}", file=sys.stderr)
        sys.exit(1)
    try:
        w, h = (int(x) for x in args.video_size.lower().split("x"))
    except Exception:
        print(f"--video-size must look like 1280x720, got {args.video_size!r}", file=sys.stderr)
        sys.exit(1)

    device = args.device
    if device == "auto":
        device = autodetect_torch_device()

    slug = slugify(args.audio.stem)
    out = (args.out_dir / slug).resolve()
    stems_dir = out / "stems"
    no_voc = stems_dir / "no_vocals.wav"
    voc = stems_dir / "vocals.wav"
    lyrics_path = out / "lyrics.json"
    aligned_path = out / "aligned.json"
    timeline_path = out / "timeline.json"
    mp4 = out / "karaoke.mp4"
    out.mkdir(parents=True, exist_ok=True)

    def should_run(name: str) -> bool:
        if args.only is not None:
            return name in args.only
        return name not in args.skip

    t0 = time.monotonic()
    print(f"Track: {args.audio} -> {out}", flush=True)

    lyrics = {"source": "none", "lines": []}
    if should_run("lyrics"):
        from karaoke.fetch_lyrics import fetch_lyrics

        print(f"[1/5] Lyrics (LRCLIB) -> {lyrics_path}", flush=True)
        duration_s = probe_audio_duration(args.audio)
        lyrics = fetch_lyrics(
            args.artist,
            args.title,
            duration_s=duration_s,
            cache_path=lyrics_path,
        )
        tag = "skipped" if lyrics.get("skipped") else "ok"
        print(
            f"      done ({tag}, source={lyrics.get('source')}, "
            f"lines={len(lyrics.get('lines') or [])})",
            flush=True,
        )
    elif lyrics_path.is_file():
        from karaoke.util import read_json

        lyrics = read_json(lyrics_path)

    if should_run("demucs"):
        from karaoke.separate import separate

        print(f"[2/5] Demucs -> {stems_dir}", flush=True)
        info = separate(
            args.audio,
            stems_dir,
            model=args.demucs_model,
            device=device,
        )
        print(
            f"      done ({'skipped' if info['skipped'] else 'ok'}, device={device})",
            flush=True,
        )

    aligned = {"source": "none", "words": []}
    if should_run("align"):
        from karaoke.align import transcribe_align

        print(f"[3/5] Align (WhisperX) -> {aligned_path}", flush=True)
        lang = args.language
        if lang is None and lyrics.get("source") in ("lrclib_synced", "lrclib_plain"):
            lang = "en"
        aligned = transcribe_align(
            voc,
            lyrics,
            cache_path=aligned_path,
            language=lang,
            model_size=args.whisper_model,
            device=device,
            compute_type=args.compute_type,
            batch_size=args.batch_size,
        )
        tag = "skipped" if aligned.get("skipped") else "ok"
        print(
            f"      done ({tag}, source={aligned.get('source')}, "
            f"words={len(aligned.get('words') or [])})",
            flush=True,
        )
    elif aligned_path.is_file():
        from karaoke.util import read_json

        aligned = read_json(aligned_path)

    timeline = {"blocks": []}
    if should_run("timing"):
        from karaoke.timing import build_line_timing

        print(f"[4/5] Timing -> {timeline_path}", flush=True)
        timeline = build_line_timing(
            aligned,
            lyrics,
            instrumental_min_gap=args.instrumental_min_gap,
            cache_path=timeline_path,
        )
        tag = "skipped" if timeline.get("skipped") else "ok"
        n_inst = sum(1 for b in (timeline.get("blocks") or []) if b.get("type") == "instrumental")
        print(
            f"      done ({tag}, lyric_lines={len(timeline.get('lines') or [])}, "
            f"instrumentals={n_inst})",
            flush=True,
        )
    elif timeline_path.is_file():
        from karaoke.util import read_json

        timeline = read_json(timeline_path)

    if should_run("render"):
        from karaoke.render import render_video

        print(f"[5/5] Render (MoviePy) -> {mp4}", flush=True)
        info = render_video(
            timeline,
            no_voc,
            mp4,
            video_w=w,
            video_h=h,
            fps=args.fps,
            bg=args.bg,
            font=args.font,
            font_size=args.font_size,
            title=args.title,
            artist=args.artist,
            title_duration=args.title_duration,
            lead_in=args.lead_in,
            float_exit_s=args.float_exit,
        )
        print(f"      done ({'skipped' if info['skipped'] else 'ok'})", flush=True)

    print(f"Elapsed: {time.monotonic() - t0:.1f}s", flush=True)
    print(f"Output: {mp4}", flush=True)


if __name__ == "__main__":
    main()
