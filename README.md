# Karaoke app (WIP)

CLI-first pipeline. Two parts ship today:

1. **Soulseek spike** — search and download a track by query.
2. **Local karaoke pipeline** — turn a local audio file into a karaoke MP4
   (Demucs stem separation → LRCLIB lyrics → WhisperX forced alignment →
   MoviePy word-highlight render).

The Soulseek output (`staging/downloads/...`) feeds directly into the
pipeline once both halves are happy. Wiring them together is the next
milestone.

## Soulseek spike

### Prerequisites

- Python 3.9+ (3.11+ recommended for later ML steps)
- `git`
- A Soulseek account (same credentials as the official client)
- Open firewall/router ports matching `[server] portrange` in the generated config (see `vendor/py-soulseek-lib/config.ini` template)

### Setup

```bash
cd karaoke-app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/bootstrap_vendor.sh   # clones py-soulseek-lib if missing
```

### Credentials

Either export:

```bash
export SOULSEEK_LOGIN='your_username'
export SOULSEEK_PASSWORD='your_password'
```

Or create `data/soulseek/config.ini` from the vendor template and set `[server] login` and `passw`.

### Run

Search only (prints numbered audio results):

```bash
./scripts/spike_soulseek.py "Artist Name Song Title"
```

Search and download row 3 into `staging/downloads/`:

```bash
./scripts/spike_soulseek.py "Artist Name Song Title" --download 3
```

Use `--search-seconds`, `--min-bitrate`, `--max-bitrate`, and `--min-speed` to tune filtering.
Restrict to one format with `--extension` (e.g. `--extension .mp3` or `--extension flac`).

```bash
./scripts/spike_soulseek.py "Artist Name Song Title" --extension .mp3 --download 1
```

### Implementation note

The spike embeds [py-soulseek-lib](https://github.com/59de44955ebd/py-soulseek-lib) (Nicotine+ networking core) under `vendor/py-soulseek-lib`. You are responsible for complying with copyright and terms when downloading or sharing audio.

## Karaoke pipeline (local audio -> MP4)

### Extra prerequisites

- `ffmpeg` on `PATH` (MoviePy uses it as the export backend; libass/`ffmpeg-full` is **not** required).
- Disk: ~1.5 GB for the default Demucs model + WhisperX / wav2vec2 alignment weights.
  Larger Whisper models cost more (medium ~1.5 GB, large-v3 ~3 GB).
- First run downloads model weights to `~/.cache/torch/hub/`,
  `~/.cache/huggingface/hub/`, and WhisperX caches.

### Setup

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

`demucs`, `whisperx`, and `torch` are heavy installs (~3+ GB total).

### Pipeline stages

| Stage | Module | Output |
|-------|--------|--------|
| lyrics | `karaoke.fetch_lyrics` | `lyrics.json` (LRCLIB synced → plain → none) |
| demucs | `karaoke.separate` | `stems/vocals.wav`, `stems/no_vocals.wav` |
| align | `karaoke.align` | `aligned.json` (WhisperX word times) |
| timing | `karaoke.timing` | `timeline.json` (lines + instrumental gaps) |
| render | `karaoke.render` | `karaoke.mp4` |

LRCLIB requests send a `User-Agent` identifying this app (required by [lrclib.net/docs](https://lrclib.net/docs)).

### Run

End-to-end with sensible defaults (auto-pick MPS/CPU for Demucs + WhisperX
alignment, `small` Whisper for ASR fallback, 1280x720 @ 30fps):

```bash
./scripts/make_karaoke.py path/to/song.mp3 --prompt
# prompts for title and artist, then builds out/<slug>/karaoke.mp4
```

Or pass metadata on the command line (needed for LRCLIB):

```bash
./scripts/make_karaoke.py song.mp3 \
  --title "Rocket Man" \
  --artist "Elton John"
```

**Lyrics:** LRCLIB synced LRC is preferred; plain lyrics are force-aligned via
WhisperX; if nothing is found, WhisperX ASR + align is the last resort.

**Title card:** A centred title/artist screen shows for `--title-duration`
seconds (default 5). If the first lyric would start before that finishes, the
pipeline prepends silence to the instrumental so the card can play first.

**Word highlight:** The current word is bright cyan; other words on the line
are dimmed. Line breaks follow the fetched lyrics (not Whisper pauses).

**Instrumental:** If the gap between two lyric lines exceeds
`--instrumental-min-gap` seconds (default 3.0), a `[Instrumental]` card is
shown for that span instead of holding the previous line.

Each stage caches to disk; re-running skips finished steps. After changing
timing or render options, delete `timeline.json` and/or `karaoke.mp4`, or use
`--only timing render`.

Common knobs:

```bash
./scripts/make_karaoke.py song.mp3 \
  --title "Rocket Man" --artist "Elton John" \
  --title-duration 6 --lead-in 0.6 \
  --instrumental-min-gap 3.0 \
  --whisper-model medium \
  --language en \
  --demucs-model htdemucs_ft \
  --bg 0x0a0a16 \
  --video-size 1920x1080
```

### Output layout

```
out/<slug>/
  stems/no_vocals.wav      # instrumental track from Demucs
  stems/vocals.wav         # vocal stem (input to WhisperX)
  lyrics.json              # LRCLIB lyrics (or source: none)
  aligned.json             # word-level timestamps from WhisperX
  timeline.json            # lyric lines + instrumental blocks
  karaoke.mp4              # final video
```

### Notes on quality / hardware

- **Demucs** and **WhisperX alignment** use Apple Silicon GPU via PyTorch MPS
  when available (`--device auto`).
- WhisperX **ASR** (plain-lyrics skeleton / no-lyrics fallback) runs on CPU on
  Apple Silicon (faster-whisper/CTranslate2 has no MPS backend); use
  `--compute-type int8` if you want a lighter ASR pass.
- Alignment on isolated vocals is much higher quality than on the full mix —
  that is why we align `vocals.wav`, not the original file.
- Use `--instrumental-min-gap 0` to disable `[Instrumental]` inserts.
