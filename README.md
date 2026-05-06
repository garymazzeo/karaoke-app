# Karaoke app (WIP)

CLI-first pipeline; this repo currently includes a **Soulseek spike** to validate search and download.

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

### Implementation note

The spike embeds [py-soulseek-lib](https://github.com/59de44955ebd/py-soulseek-lib) (Nicotine+ networking core) under `vendor/py-soulseek-lib`. You are responsible for complying with copyright and terms when downloading or sharing audio.
