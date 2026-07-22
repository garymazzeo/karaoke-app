"""MoviePy karaoke video render with per-word highlight and [Instrumental] cards."""

from __future__ import annotations

from pathlib import Path

from karaoke.util import parse_hex_color


def _compute_intro_pad(
    title_duration: float,
    first_lyric_start: float | None,
    *,
    has_title: bool,
) -> float:
    if not has_title or title_duration <= 0:
        return 0.0
    if first_lyric_start is None:
        return title_duration
    if first_lyric_start < title_duration:
        return title_duration
    return 0.0


def _first_lyric_start(blocks: list[dict]) -> float | None:
    for b in blocks:
        if b.get("type") == "lyrics":
            return float(b["start"])
    return None


def _load_font(font_name: str, size: int):
    from PIL import ImageFont

    candidates = [
        font_name,
        f"/System/Library/Fonts/Supplemental/{font_name}.ttf",
        f"/System/Library/Fonts/{font_name}.ttf",
        f"/Library/Fonts/{font_name}.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _active_word_index(words: list[dict], t: float, pad: float) -> int:
    """Index of the word being sung at time t (timeline includes intro pad)."""
    if not words:
        return -1
    for i, w in enumerate(words):
        ws = float(w["start"]) + pad
        we = float(w["end"]) + pad
        if ws <= t < we:
            return i
    # After last word ends but line still visible: keep last highlighted
    if t >= float(words[-1]["end"]) + pad:
        return len(words) - 1
    # Before first word: none highlighted
    if t < float(words[0]["start"]) + pad:
        return -1
    # Between words: highlight the upcoming one or previous
    for i, w in enumerate(words):
        if t < float(w["start"]) + pad:
            return max(0, i - 1)
    return len(words) - 1


def _draw_centered_line(
    draw,
    text: str,
    *,
    font,
    fill,
    video_w: int,
    y: int,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    x = (video_w - tw) // 2
    draw.text((x, y), text, font=font, fill=fill)


def _draw_karaoke_line(
    draw,
    words: list[dict],
    *,
    active: int,
    font,
    dim_fill,
    hot_fill,
    video_w: int,
    y: int,
) -> None:
    if not words:
        return
    tokens = [str(w["word"]).strip() for w in words]
    # Measure total width including spaces
    space_w = draw.textbbox((0, 0), " ", font=font)[2]
    widths = []
    for tok in tokens:
        bb = draw.textbbox((0, 0), tok, font=font)
        widths.append(bb[2] - bb[0])
    total = sum(widths) + space_w * max(0, len(tokens) - 1)
    x = (video_w - total) // 2
    for i, tok in enumerate(tokens):
        fill = hot_fill if i == active else dim_fill
        draw.text((x, y), tok, font=font, fill=fill)
        x += widths[i] + space_w


def render_video(
    timeline: dict,
    instrumental: Path,
    out_mp4: Path,
    *,
    video_w: int = 1280,
    video_h: int = 720,
    fps: int = 30,
    bg: str = "black",
    font: str = "Helvetica",
    font_size: int = 64,
    title: str | None = None,
    artist: str | None = None,
    title_duration: float = 5.0,
    lead_in: float = 0.45,
    float_exit_s: float = 0.32,
) -> dict:
    """
    Composite word-highlight lyrics + [Instrumental] cards over instrumental audio.
    """
    out_mp4 = Path(out_mp4)
    instrumental = Path(instrumental)
    if out_mp4.is_file():
        return {"skipped": True, "mp4": str(out_mp4)}
    if not instrumental.is_file():
        raise FileNotFoundError(f"instrumental stem missing at {instrumental}")

    from moviepy import AudioFileClip, VideoClip
    from PIL import Image, ImageDraw
    import numpy as np

    blocks = timeline.get("blocks") or []
    has_title = bool((title or "").strip() or (artist or "").strip())
    first_start = _first_lyric_start(blocks)
    intro_pad = _compute_intro_pad(
        title_duration, first_start, has_title=has_title
    )

    audio = AudioFileClip(str(instrumental))
    if intro_pad > 0.01:
        from moviepy import concatenate_audioclips
        from moviepy.audio.AudioClip import AudioArrayClip

        nch = getattr(audio, "nchannels", 2) or 2
        fps_a = int(getattr(audio, "fps", 44100) or 44100)
        n_samples = max(1, int(round(intro_pad * fps_a)))
        silence = AudioArrayClip(np.zeros((n_samples, nch), dtype=np.float32), fps=fps_a)
        audio = concatenate_audioclips([silence, audio])

    duration = float(audio.duration)
    bg_rgb = parse_hex_color(bg)
    lyric_font = _load_font(font, font_size)
    title_font = _load_font(font, int(font_size * 1.35))
    inst_font = _load_font(font, int(font_size * 0.85))
    artist_font = _load_font(font, int(font_size * 0.7))

    hot = (0, 255, 255)  # cyan highlight
    dim = (200, 200, 200)
    white = (255, 255, 255)
    inst_color = (192, 200, 216)
    y_lyrics = int(video_h * 0.72)
    y_title = int(video_h * 0.42)
    y_artist = int(video_h * 0.52)

    # Precompute shifted blocks for rendering
    shifted: list[dict] = []
    for b in blocks:
        if b["type"] == "instrumental":
            shifted.append(
                {
                    "type": "instrumental",
                    "start": float(b["start"]) + intro_pad,
                    "end": float(b["end"]) + intro_pad,
                }
            )
        else:
            shifted.append(
                {
                    "type": "lyrics",
                    "start": float(b["start"]) + intro_pad,
                    "end": float(b["end"]) + intro_pad,
                    "words": b.get("words") or [],
                    "text": b.get("text") or "",
                    "display_start": float(b["start"]) + intro_pad - lead_in,
                    "display_end": float(b["end"]) + intro_pad + float_exit_s,
                }
            )

    def make_frame(t: float):
        img = Image.new("RGB", (video_w, video_h), bg_rgb)
        draw = ImageDraw.Draw(img)

        if has_title and t < title_duration:
            t_line = (title or "").strip()
            a_line = (artist or "").strip()
            if t_line:
                _draw_centered_line(
                    draw, t_line, font=title_font, fill=white, video_w=video_w, y=y_title
                )
            if a_line:
                _draw_centered_line(
                    draw, a_line, font=artist_font, fill=dim, video_w=video_w, y=y_artist
                )
            return np.array(img)

        # Prefer instrumental card when overlapping a gap
        for b in shifted:
            if b["type"] == "instrumental" and b["start"] <= t < b["end"]:
                _draw_centered_line(
                    draw,
                    "[Instrumental]",
                    font=inst_font,
                    fill=inst_color,
                    video_w=video_w,
                    y=y_lyrics,
                )
                return np.array(img)

        for b in shifted:
            if b["type"] != "lyrics":
                continue
            if b["display_start"] <= t < b["display_end"]:
                words_shifted = [
                    {
                        "word": w["word"],
                        "start": float(w["start"]) + intro_pad,
                        "end": float(w["end"]) + intro_pad,
                    }
                    for w in b["words"]
                ]
                active = _active_word_index(words_shifted, t, pad=0.0)
                if words_shifted:
                    _draw_karaoke_line(
                        draw,
                        words_shifted,
                        active=active,
                        font=lyric_font,
                        dim_fill=dim,
                        hot_fill=hot,
                        video_w=video_w,
                        y=y_lyrics,
                    )
                elif b.get("text"):
                    _draw_centered_line(
                        draw,
                        b["text"],
                        font=lyric_font,
                        fill=dim,
                        video_w=video_w,
                        y=y_lyrics,
                    )
                break

        return np.array(img)

    video = VideoClip(make_frame, duration=duration)
    video = video.with_fps(fps)
    video = video.with_audio(audio)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Writing {out_mp4} ...", flush=True)
    video.write_videofile(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        audio_codec="aac",
        bitrate="6000k",
        audio_bitrate="192k",
        logger="bar",
    )
    video.close()
    audio.close()
    return {
        "skipped": False,
        "mp4": str(out_mp4),
        "intro_pad": intro_pad,
        "duration": duration,
    }
