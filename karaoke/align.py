"""WhisperX forced alignment of lyrics to vocal audio."""

from __future__ import annotations

import re
from pathlib import Path

from karaoke.util import probe_audio_duration, read_json, write_json

# Characters WhisperX wav2vec2 dictionaries often lack; strip lightly.
_NON_ALIGN_CHARS = re.compile(r"[^\w\s'\-]", re.UNICODE)


def _normalize_align_text(text: str) -> str:
    """Keep words alignable; drop symbols that break the phoneme dictionary."""
    text = text.replace("&", " and ")
    text = _NON_ALIGN_CHARS.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _segments_from_synced(lines: list[dict], audio_duration: float) -> list[dict]:
    segments: list[dict] = []
    for i, line in enumerate(lines):
        text = _normalize_align_text(line.get("text") or "")
        if not text:
            continue
        start = float(line["start"]) if line.get("start") is not None else 0.0
        if i + 1 < len(lines) and lines[i + 1].get("start") is not None:
            end = float(lines[i + 1]["start"])
        else:
            end = min(audio_duration, start + max(4.0, len(text.split()) * 0.6))
        if end <= start:
            end = start + 0.5
        segments.append(
            {
                "text": text,
                "start": start,
                "end": end,
                "line_index": i,
            }
        )
    return segments


def _segments_from_plain(lines: list[dict], audio_duration: float) -> list[dict]:
    """Distribute plain lyric lines evenly across the vocal duration as align windows."""
    usable = [
        (i, _normalize_align_text(ln.get("text") or ""))
        for i, ln in enumerate(lines)
        if _normalize_align_text(ln.get("text") or "")
    ]
    if not usable:
        return []
    n = len(usable)
    dur = max(1.0, audio_duration)
    # Leave a little head/tail slack so early/late vocals aren't clipped.
    pad = min(2.0, dur * 0.02)
    usable_dur = max(1.0, dur - 2 * pad)
    slot = usable_dur / n
    overlap = min(0.35, slot * 0.15)
    segments: list[dict] = []
    for k, (line_index, text) in enumerate(usable):
        start = pad + k * slot - (overlap if k > 0 else 0.0)
        end = pad + (k + 1) * slot + (overlap if k < n - 1 else 0.0)
        start = max(0.0, start)
        end = min(dur, max(start + 0.4, end))
        segments.append(
            {
                "text": text,
                "start": start,
                "end": end,
                "line_index": line_index,
            }
        )
    return segments


def _words_from_aligned_segments(
    aligned_segments: list[dict],
    line_index_by_seg: list[int | None],
) -> list[dict]:
    words: list[dict] = []
    for seg, line_index in zip(aligned_segments, line_index_by_seg):
        for w in seg.get("words") or []:
            if w.get("start") is None or w.get("end") is None:
                continue
            token = (w.get("word") or "").strip()
            if not token:
                continue
            words.append(
                {
                    "word": token,
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "line_index": line_index,
                    "score": w.get("score"),
                }
            )
    return words


def _force_align_segments(
    vocals: Path,
    segments: list[dict],
    *,
    language: str,
    device: str,
) -> list[dict]:
    import whisperx  # type: ignore

    audio = whisperx.load_audio(str(vocals))
    align_device = device
    print(f"  Force-aligning {len(segments)} lyric segments (lang={language}) on {align_device} ...", flush=True)
    try:
        align_model, metadata = whisperx.load_align_model(
            language_code=language, device=align_device
        )
    except Exception as exc:
        if align_device != "cpu":
            print(f"  Align model failed on {align_device} ({exc}); retrying on cpu ...", flush=True)
            align_device = "cpu"
            align_model, metadata = whisperx.load_align_model(
                language_code=language, device=align_device
            )
        else:
            raise
    payload = [
        {"text": s["text"], "start": s["start"], "end": s["end"]} for s in segments
    ]
    aligned = whisperx.align(
        payload,
        align_model,
        metadata,
        audio,
        align_device,
        return_char_alignments=False,
    )
    del align_model
    return aligned.get("segments") or []


def _asr_then_align(
    vocals: Path,
    *,
    language: str | None,
    model_size: str,
    device: str,
    compute_type: str,
    batch_size: int,
) -> tuple[list[dict], str]:
    import whisperx  # type: ignore

    audio = whisperx.load_audio(str(vocals))
    asr_device = device
    # faster-whisper backend inside WhisperX has no MPS; use CPU for ASR on Apple Silicon.
    if device == "mps":
        asr_device = "cpu"
        compute_type = compute_type if compute_type in ("int8", "float32") else "int8"

    print(
        f"  Loading WhisperX ASR '{model_size}' on {asr_device} ({compute_type}) ...",
        flush=True,
    )
    model = whisperx.load_model(
        model_size,
        asr_device,
        compute_type=compute_type,
        language=language,
    )
    print(f"  Transcribing {vocals.name} ...", flush=True)
    result = model.transcribe(audio, batch_size=batch_size)
    detected = result.get("language") or language or "en"
    del model

    align_device = device
    print(f"  Aligning ASR segments (lang={detected}) on {align_device} ...", flush=True)
    try:
        align_model, metadata = whisperx.load_align_model(
            language_code=detected, device=align_device
        )
    except Exception as exc:
        if align_device != "cpu":
            print(f"  Align model failed on {align_device} ({exc}); retrying on cpu ...", flush=True)
            align_device = "cpu"
            align_model, metadata = whisperx.load_align_model(
                language_code=detected, device=align_device
            )
        else:
            raise
    aligned = whisperx.align(
        result["segments"],
        align_model,
        metadata,
        audio,
        align_device,
        return_char_alignments=False,
    )
    del align_model
    return aligned.get("segments") or [], detected


def _match_plain_to_asr_skeleton(
    lyric_lines: list[dict],
    asr_segments: list[dict],
    audio_duration: float,
) -> list[dict]:
    """
    Use ASR segment bounds as a timing skeleton; replace text with lyric lines.
    Walk both lists in order (same song order assumption).
    """
    lyric_texts = [
        (i, _normalize_align_text(ln.get("text") or ""))
        for i, ln in enumerate(lyric_lines)
        if _normalize_align_text(ln.get("text") or "")
    ]
    if not lyric_texts:
        return []
    if not asr_segments:
        return _segments_from_plain(lyric_lines, audio_duration)

    # Expand/compress ASR windows to lyric line count by linear remapping of indices.
    n_l = len(lyric_texts)
    n_a = len(asr_segments)
    segments: list[dict] = []
    for k, (line_index, text) in enumerate(lyric_texts):
        a_idx = int(round(k * (n_a - 1) / max(1, n_l - 1))) if n_l > 1 else 0
        a_idx = max(0, min(n_a - 1, a_idx))
        seg = asr_segments[a_idx]
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or (start + 1.0))
        # Widen window slightly toward neighbors for DTW room
        if k > 0 and segments:
            start = min(start, segments[-1]["end"])
        if end <= start:
            end = start + 0.5
        segments.append(
            {
                "text": text,
                "start": start,
                "end": end,
                "line_index": line_index,
            }
        )
    # Ensure monotonic non-overlapping-ish windows by pushing ends forward
    for i in range(len(segments) - 1):
        mid = (segments[i]["start"] + segments[i + 1]["start"]) / 2.0
        if segments[i]["end"] > mid:
            segments[i]["end"] = max(segments[i]["start"] + 0.2, mid)
        if segments[i + 1]["start"] < segments[i]["end"]:
            segments[i + 1]["start"] = segments[i]["end"]
    if segments:
        segments[-1]["end"] = min(
            audio_duration,
            max(segments[-1]["end"], segments[-1]["start"] + 0.5),
        )
    return segments


def transcribe_align(
    vocals: Path,
    lyrics: dict,
    *,
    cache_path: Path | None = None,
    language: str | None = None,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "float32",
    batch_size: int = 8,
) -> dict:
    """
    Align lyrics text to vocals with WhisperX, or ASR+align when no lyrics.

    Returns {source, language, words: [...], skipped}.
    """
    if cache_path is not None and cache_path.is_file():
        data = read_json(cache_path)
        data["skipped"] = True
        return data

    vocals = Path(vocals)
    if not vocals.is_file():
        raise FileNotFoundError(f"vocals stem missing at {vocals}")

    source = lyrics.get("source") or "none"
    lyric_lines = lyrics.get("lines") or []
    audio_duration = probe_audio_duration(vocals) or 0.0
    if audio_duration <= 0:
        audio_duration = 300.0

    lang = language or "en"
    mode = "asr"

    if source == "lrclib_synced" and lyric_lines:
        segments = _segments_from_synced(lyric_lines, audio_duration)
        if segments:
            aligned_segs = _force_align_segments(
                vocals, segments, language=lang, device=device
            )
            line_idxs = [s.get("line_index") for s in segments]
            # Align may drop/merge segments; zip by min length
            n = min(len(aligned_segs), len(line_idxs))
            words = _words_from_aligned_segments(aligned_segs[:n], line_idxs[:n])
            # If align returned fewer segments, try to remap remaining by order
            if len(aligned_segs) != len(segments) and not words:
                # fallback: assign line_index by position
                line_idxs = [
                    segments[min(i, len(segments) - 1)].get("line_index")
                    for i in range(len(aligned_segs))
                ]
                words = _words_from_aligned_segments(aligned_segs, line_idxs)
            if words:
                mode = "forced_synced"
                result = {
                    "source": mode,
                    "language": lang,
                    "words": words,
                    "skipped": False,
                }
                if cache_path is not None:
                    write_json(
                        cache_path,
                        {k: v for k, v in result.items() if k != "skipped"},
                    )
                return result

    if source == "lrclib_plain" and lyric_lines:
        # Prefer ASR skeleton for plain lyrics timing, then force-align real text.
        asr_segs, detected = _asr_then_align(
            vocals,
            language=language,
            model_size=model_size,
            device=device,
            compute_type=compute_type,
            batch_size=batch_size,
        )
        lang = language or detected or "en"
        segments = _match_plain_to_asr_skeleton(lyric_lines, asr_segs, audio_duration)
        if segments:
            aligned_segs = _force_align_segments(
                vocals, segments, language=lang, device=device
            )
            line_idxs = [s.get("line_index") for s in segments]
            n = min(len(aligned_segs), len(line_idxs))
            words = _words_from_aligned_segments(aligned_segs[:n], line_idxs[:n])
            if not words and aligned_segs:
                line_idxs = [
                    segments[min(i, len(segments) - 1)].get("line_index")
                    for i in range(len(aligned_segs))
                ]
                words = _words_from_aligned_segments(aligned_segs, line_idxs)
            if words:
                mode = "forced_plain"
                result = {
                    "source": mode,
                    "language": lang,
                    "words": words,
                    "skipped": False,
                }
                if cache_path is not None:
                    write_json(
                        cache_path,
                        {k: v for k, v in result.items() if k != "skipped"},
                    )
                return result

    # Last resort: WhisperX ASR + align (no external lyrics)
    aligned_segs, detected = _asr_then_align(
        vocals,
        language=language,
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        batch_size=batch_size,
    )
    words: list[dict] = []
    for seg_i, seg in enumerate(aligned_segs):
        for w in seg.get("words") or []:
            if w.get("start") is None or w.get("end") is None:
                continue
            token = (w.get("word") or "").strip()
            if not token:
                continue
            words.append(
                {
                    "word": token,
                    "start": float(w["start"]),
                    "end": float(w["end"]),
                    "line_index": seg_i,
                    "score": w.get("score"),
                }
            )
    result = {
        "source": "whisperx_asr",
        "language": detected,
        "words": words,
        "skipped": False,
    }
    if cache_path is not None:
        write_json(cache_path, {k: v for k, v in result.items() if k != "skipped"})
    return result
