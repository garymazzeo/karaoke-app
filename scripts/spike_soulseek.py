#!/usr/bin/env python3
"""
Soulseek spike: connect, search, list audio results, optionally download one file.

Uses py-soulseek-lib (Nicotine+ core) from vendor/py-soulseek-lib.
See README.md for credentials and setup.
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import shutil
import sys
import threading
import time
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

VENDOR_ROOT = REPO_ROOT / "vendor" / "py-soulseek-lib"
if not (VENDOR_ROOT / "pynicotine" / "pynicotine.py").is_file():
    print(
        "Missing py-soulseek-lib. Run: bash scripts/bootstrap_vendor.sh",
        file=sys.stderr,
    )
    sys.exit(1)
sys.path.insert(0, str(VENDOR_ROOT))

from pynicotine.config import config  # noqa: E402
from pynicotine.logfacility import log  # noqa: E402
from pynicotine.pynicotine import NicotineCore  # noqa: E402
from pynicotine.slskmessages import UserStatus  # noqa: E402

# region agent log
_DEBUG_LOG_PATH = REPO_ROOT / ".cursor" / "debug-e9fb1c.log"


def _agent_debug_ndjson(
    hypothesis_id: str,
    location: str,
    message: str,
    data: dict,
    run_id: str = "post-fix",
) -> None:
    payload = {
        "sessionId": "e9fb1c",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        _DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_DEBUG_LOG_PATH, "a", encoding="utf-8") as df:
            df.write(json.dumps(payload, default=str) + "\n")
    except OSError:
        pass


# endregion


AUDIO_EXTENSIONS = (
    ".mp3",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wav",
)


def _normalize_extension(ext: str) -> str:
    ext = ext.strip().lower()
    if not ext.startswith("."):
        ext = f".{ext}"
    return ext


def _parse_extension(value: str) -> str:
    ext = _normalize_extension(value)
    if ext not in AUDIO_EXTENSIONS:
        allowed = ", ".join(AUDIO_EXTENSIONS)
        raise argparse.ArgumentTypeError(
            f"unsupported extension {ext!r}; choose from: {allowed}"
        )
    return ext


def _prepare_config(
    config_path: Path,
    data_dir: Path,
    login: str,
    password: str,
    download_dir: Path,
) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    download_dir.mkdir(parents=True, exist_ok=True)
    template = VENDOR_ROOT / "config.ini"
    if not template.is_file():
        raise FileNotFoundError(f"Missing template {template}")
    shutil.copy(template, config_path)
    # H1: default BasicInterpolation treats '%' in values as interpolation (e.g. %(ref)s).
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(config_path)
    parser["server"]["login"] = login
    parser["server"]["passw"] = password
    parser["transfers"]["downloaddir"] = str(download_dir.resolve())
    with open(config_path, "w", encoding="utf-8") as f:
        parser.write(f)


def _resolve_credentials(args: argparse.Namespace) -> tuple[str, str]:
    login = os.environ.get("SOULSEEK_LOGIN", "").strip()
    password = os.environ.get("SOULSEEK_PASSWORD", "").strip()
    if args.login:
        login = args.login
    if args.password:
        password = args.password
    return login, password


class SoulseekSpike:
    def __init__(
        self,
        *,
        extensions: tuple[str, ...],
        min_speed: int,
        min_bitrate: int,
        max_bitrate: int,
        max_results: int,
    ):
        self._core = NicotineCore(None, None)
        self._network_msgs: deque = deque()
        self._search_results: dict[int, list[dict]] = {}
        self._search_finished: dict[int, bool] = {}
        self._login_failed = False
        self._boot = threading.Event()
        self._connect_ok = False

        self._extensions = extensions
        self._min_speed = min_speed
        self._min_bitrate = min_bitrate
        self._max_bitrate = max_bitrate
        self._max_results = max_results

        sys.excepthook = self._on_critical_error
        threading.excepthook = self._on_critical_error_threading  # type: ignore[attr-defined]

        self._core.on("search_do_search", self._on_do_search)
        self._core.on("search_show_search_result", self._on_show_search_result)
        self._core.on("invalid_password", self._on_invalid_password)

    def _on_critical_error(self, _exc_type, exc_value, _tb):
        self._core.quit()
        raise exc_value

    @staticmethod
    def _on_critical_error_threading(args):
        raise args.exc_value

    def _on_invalid_password(self, *_):
        self._login_failed = True

    def _on_do_search(self, token, _search_term):
        self._search_results[token] = []
        self._search_finished[token] = False

    def _on_show_search_result(self, msg, username):
        if self._search_finished.get(msg.token):
            return
        if not msg.freeulslots or msg.ulspeed < self._min_speed:
            return
        for song in msg.list:
            _code, relpath, size, _ext, attrs = song
            lower = relpath.lower()
            if not lower.endswith(self._extensions):
                continue
            br = attrs.get("0")
            if br is not None and (br < self._min_bitrate or br > self._max_bitrate):
                continue
            self._search_results[msg.token].append(
                {
                    "user": username,
                    "file": relpath,
                    "size": size,
                    "bitrate": br,
                    "ulspeed": msg.ulspeed,
                }
            )
            if len(self._search_results[msg.token]) >= self._max_results:
                self._search_finished[msg.token] = True
                break

    def search(self, search_term: str) -> int:
        return self._core.search.do_search(search_term)

    def stop_search(self, token: int) -> None:
        self._core.search.remove_search(token)
        self._search_finished[token] = True

    def results_ready(self, token: int) -> bool:
        return self._search_finished.get(token, False)

    def take_results(self, token: int) -> list[dict]:
        rows = list(self._search_results.pop(token, []))
        self._search_finished.pop(token, None)
        return rows

    def download_file(self, user: str, remote_path: str, dest_dir: str, size: int = 0):
        return self._core.transfers.get_file(user, remote_path, path=dest_dir, size=size)

    def run_network_loop(self):
        self._core.start(self._network_msgs.extend)
        self._connect_ok = bool(self._core.connect())
        self._boot.set()
        if not self._connect_ok:
            return
        while not self._core.shutdown:
            if self._network_msgs:
                batch = []
                while self._network_msgs:
                    batch.append(self._network_msgs.popleft())
                self._core.network_event(batch)
            time.sleep(1 / 60)

    def wait_logged_in(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._login_failed:
                return False
            if self._core.logged_in:
                return True
            time.sleep(0.05)
        return False

    def quit(self):
        self._core.quit()


def _fmt_row(i: int, r: dict) -> str:
    br = r["bitrate"]
    br_s = f"{br}kbps" if br is not None else "?"
    sz = r["size"] or 0
    sz_s = f"{sz / (1024 * 1024):.1f}MiB" if sz else "?"
    return f"{i:4}  {r['user'][:18]:18}  {sz_s:>8}  {br_s:>7}  {r['file']}"


def _wait_peer_status_for_download(core: NicotineCore, username: str, timeout: float) -> bool:
    """Block until the Soulseek server reports peer status, or fail if offline / timeout.

    Nicotine's get_file() treats a peer not yet present in user_statuses as logged off
    (race with async watch_user / GetUserStatus handling on the network thread).
    """
    deadline = time.monotonic() + timeout
    core.watch_user(username, force_update=True)
    while time.monotonic() < deadline:
        st = core.user_statuses.get(username)
        if st is not None:
            return st != UserStatus.OFFLINE
        time.sleep(0.05)
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Soulseek search/download spike")
    p.add_argument("query", help='Search string, e.g. "Artist Title"')
    p.add_argument(
        "--config",
        type=Path,
        help="Path to soulseek config.ini (default: data/soulseek/config.ini)",
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        help="Nicotine data directory (default: data/soulseek/nicotine_data)",
    )
    p.add_argument(
        "--download",
        type=int,
        default=None,
        metavar="N",
        help="Download result row N (1-based) after search",
    )
    p.add_argument("--search-seconds", type=float, default=15.0)
    p.add_argument("--login-timeout", type=float, default=45.0)
    p.add_argument("--download-timeout", type=float, default=600.0)
    p.add_argument(
        "--peer-status-timeout",
        type=float,
        default=20.0,
        help="Max seconds to wait for server-reported peer status before QueueUpload",
    )
    p.add_argument("--min-speed", type=int, default=32768, help="Min peer upload speed (bytes/s)")
    p.add_argument("--min-bitrate", type=int, default=64)
    p.add_argument("--max-bitrate", type=int, default=320)
    p.add_argument("--max-results", type=int, default=200)
    p.add_argument(
        "--extension",
        type=_parse_extension,
        default=None,
        metavar="EXT",
        help=(
            "Only list files with this extension "
            f"({', '.join(AUDIO_EXTENSIONS)}); leading dot optional"
        ),
    )
    p.add_argument("--login", default=None, help="Override SOULSEEK_LOGIN")
    p.add_argument("--password", default=None, help="Override SOULSEEK_PASSWORD")
    args = p.parse_args()

    login, password = _resolve_credentials(args)
    cfg_path = (args.config or (REPO_ROOT / "data/soulseek" / "config.ini")).resolve()
    data_dir = (args.data_dir or (REPO_ROOT / "data/soulseek" / "nicotine_data")).resolve()
    staging = (REPO_ROOT / "staging" / "downloads").resolve()

    if login and password:
        _prepare_config(cfg_path, data_dir, login, password, staging)
    elif not cfg_path.is_file():
        shutil.copy(VENDOR_ROOT / "config.ini", cfg_path)
        print(
            f"Wrote template config to {cfg_path}. "
            "Set SOULSEEK_LOGIN and SOULSEEK_PASSWORD, or edit [server] login/passw.",
            file=sys.stderr,
        )
        sys.exit(1)

    log.log_levels = set(config.sections["logging"].get("debugmodes") or [])
    config.load_config(str(cfg_path), str(data_dir))

    if config.need_config():
        print(
            "Soulseek username/password missing. "
            "Export SOULSEEK_LOGIN and SOULSEEK_PASSWORD or edit config.",
            file=sys.stderr,
        )
        sys.exit(1)

    extensions = AUDIO_EXTENSIONS if args.extension is None else (args.extension,)
    app = SoulseekSpike(
        extensions=extensions,
        min_speed=args.min_speed,
        min_bitrate=args.min_bitrate,
        max_bitrate=args.max_bitrate,
        max_results=args.max_results,
    )

    net_thread = threading.Thread(
        target=app.run_network_loop,
        daemon=True,
        name="slsk-network",
    )
    net_thread.start()

    if not app._boot.wait(timeout=10):
        print("Soulseek client failed to start.", file=sys.stderr)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)
    if not app._connect_ok:
        print(
            "Soulseek connect() failed (check [server] portrange in config — "
            "ports must be free and usable).",
            file=sys.stderr,
        )
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)

    if not app.wait_logged_in(args.login_timeout):
        print("Login failed or timed out (wrong password / server issue).", file=sys.stderr)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)

    token = app.search(args.query)
    print(f"Searching for: {args.query!r} (token {token}) …", flush=True)
    deadline = time.monotonic() + args.search_seconds
    while time.monotonic() < deadline and not app.results_ready(token):
        time.sleep(0.2)
    app.stop_search(token)
    rows = app.take_results(token)
    if not rows:
        print("No matching audio results (try a broader query or relax filters).", flush=True)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(0)

    for i, row in enumerate(rows, start=1):
        print(_fmt_row(i, row), flush=True)

    if args.download is None:
        app.quit()
        net_thread.join(timeout=5)
        return

    idx = args.download
    if idx < 1 or idx > len(rows):
        print(f"Invalid --download {idx}; choose 1–{len(rows)}.", file=sys.stderr)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)

    choice = rows[idx - 1]
    dest = str(staging)
    print(
        f"Downloading row {idx}: {choice['file']!r} from {choice['user']!r} → {dest}",
        flush=True,
    )
    core = app._core
    peer = choice["user"]
    if not _wait_peer_status_for_download(core, peer, args.peer_status_timeout):
        print(
            f"Peer {peer!r} is offline, or the server did not report status within "
            f"{args.peer_status_timeout}s (try increasing --peer-status-timeout).",
            file=sys.stderr,
        )
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)
    # region agent log
    in_statuses = peer in core.user_statuses
    status_val = core.user_statuses.get(peer)
    _agent_debug_ndjson(
        "H1",
        "spike_soulseek.py:pre_download",
        "peer presence in user_statuses before get_file",
        {
            "peer": peer,
            "in_user_statuses": in_statuses,
            "user_status": status_val,
            "watched": peer in core.watched_users,
        },
    )
    _agent_debug_ndjson(
        "H2",
        "spike_soulseek.py:pre_download",
        "session logged_in before get_file",
        {"logged_in": bool(core.logged_in)},
    )
    _agent_debug_ndjson(
        "H3",
        "spike_soulseek.py:pre_download",
        "peer considered offline before get_file",
        {
            "offline": (status_val == UserStatus.OFFLINE) if status_val is not None else None,
        },
    )
    # endregion
    transfer = app.download_file(
        choice["user"], choice["file"], dest, size=choice["size"] or 0
    )
    # region agent log
    _agent_debug_ndjson(
        "H1",
        "spike_soulseek.py:post_download",
        "transfer status immediately after get_file",
        {"status": getattr(transfer, "status", None), "peer": peer},
    )
    time.sleep(0.25)
    _agent_debug_ndjson(
        "H1",
        "spike_soulseek.py:post_download_delayed",
        "peer user_statuses after short delay (network thread may catch up)",
        {
            "peer": peer,
            "in_user_statuses": peer in core.user_statuses,
            "user_status": core.user_statuses.get(peer),
        },
    )
    # endregion
    if transfer is None:
        print("Download not started (already queued or duplicate).", file=sys.stderr)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)

    dl_deadline = time.monotonic() + args.download_timeout
    while time.monotonic() < dl_deadline:
        if transfer.status == "Finished":
            base = os.path.basename(choice["file"].replace("\\", os.sep))
            final_path = os.path.join(dest, base)
            print(f"Finished: {final_path}", flush=True)
            break
        if transfer.status in ("Filtered", "Cannot connect", "Local file error", "User logged off"):
            print(f"Download failed: {transfer.status}", file=sys.stderr)
            app.quit()
            net_thread.join(timeout=5)
            sys.exit(1)
        if transfer.size and transfer.last_byte_offset is not None:
            pct = 100.0 * transfer.last_byte_offset / transfer.size
            print(f"\r  Progress: {pct:.1f}%", end="", flush=True)
        time.sleep(0.3)
    else:
        print("\nDownload timed out.", file=sys.stderr)
        app.quit()
        net_thread.join(timeout=5)
        sys.exit(1)

    app.quit()
    net_thread.join(timeout=10)


if __name__ == "__main__":
    main()
