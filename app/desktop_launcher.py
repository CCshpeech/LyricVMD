"""Open the portable studio in an Edge app window and supervise its lifetime."""

import argparse
import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
import webbrowser


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.server import Studio, atomic_json


def edge_executable():
    for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
        if base := os.environ.get(key):
            candidate = Path(base) / "Microsoft/Edge/Application/msedge.exe"
            if candidate.is_file():
                return candidate
    return shutil.which("msedge")


def edge_window(pid):
    user32 = ctypes.windll.user32
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    found = False

    @callback_type
    def check(hwnd, _):
        nonlocal found
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value != pid or not user32.IsWindowVisible(hwnd):
            return True
        name = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, name, len(name))
        title = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, len(title))
        found = name.value == "Chrome_WidgetWin_1" and "LyricVMD" in title.value
        return not found

    user32.EnumWindows(check, 0)
    return found


def browser(server):
    url = server.origin + "/#" + server.token
    edge = edge_executable() if os.name == "nt" else None
    if edge:
        cache = server.root / "cache"
        command = [str(edge), f"--app={url}", f"--user-data-dir={cache / 'edge-profile'}",
                   f"--disk-cache-dir={cache / 'edge-disk'}", "--window-size=1280,820",
                   "--no-first-run", "--no-default-browser-check", "--disable-background-mode",
                   "--disable-background-networking", "--disable-breakpad"]
        try:
            return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
        except OSError:
            pass
    if not webbrowser.open(url):
        raise RuntimeError("Could not open a browser")
    return None


def supervise(server, edge):
    opened = time.monotonic()
    was_visible = False
    disappeared = None
    while not server.exit_requested.wait(1):
        now = time.monotonic()
        if edge and edge.poll() is None:
            if edge_window(edge.pid):
                was_visible = True
                disappeared = None
                continue
        if was_visible:
            disappeared = disappeared or now
            if now - disappeared > 3:
                break
        elif server.beats and now - server.last_heartbeat > 24:
            break
        elif not server.beats and now - opened > 90:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", default=0, type=int)
    parser.add_argument("--data-dir", type=Path, default=ROOT, help="Override portable state location")
    args = parser.parse_args()
    with Studio(args.data_dir, args.port) as studio:
        thread = threading.Thread(target=studio.serve_forever, daemon=True)
        session = studio.root / f"cache/listen-{studio.server_port}.json"
        atomic_json(session, {"url": studio.origin, "token": studio.token, "pid": os.getpid()})
        thread.start()
        edge = None
        try:
            if args.no_browser:
                print(f"LyricVMD listening at {studio.origin}", flush=True)
                studio.exit_requested.wait()
            else:
                edge = browser(studio)
                supervise(studio, edge)
        except KeyboardInterrupt:
            pass
        finally:
            studio.shutdown()
            studio.cleanup()
            thread.join()
            session.unlink(missing_ok=True)
            if edge and edge.poll() is None:
                try:
                    edge.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    edge.terminate()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log = os.environ.get("LYRICVMD_LAUNCH_LOG")
        if log:
            with Path(log).open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
            if "--no-browser" not in sys.argv:
                ctypes.windll.user32.MessageBoxW(None, "See cache\\launcher.log for details.", "LyricVMD", 16)
        raise
