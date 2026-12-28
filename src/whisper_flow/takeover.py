"""Which copy wins when one is launched while another is running.

Only one daemon can hold the hotkeys. Refusing every second copy meant an
old build left running for weeks turned each newer one away: the download
"did not run", with only "already running" to say so. The copy just opened
now takes over from an older one.

The running daemon writes its pid and build into the lock file. A daemon from
before this wrote no build, which is how it is known to be older.
"""

import os
import signal
import sys
from pathlib import Path

from .logging import log
from .restart import _wait_for_exit, daemon_pid
from .updater import _version_tuple
from .version import build_version

STOP_S = 5.0
KILL_S = 2.0


def record(path: Path) -> None:
    """Say who holds the instance. Call only once it is held."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{os.getpid()}\n{build_version()}", encoding="utf-8")
    except OSError as e:
        log(f"[DAEMON] could not record the instance holder: {e}")


def running_build(path: Path) -> str | None:
    """The build the running daemon recorded, or None if it recorded none."""
    lines = _lines(path)
    return lines[1] if len(lines) > 1 else None


def should_replace(mine: str, theirs: str | None) -> bool:
    """Whether a launch of `mine` takes over from a running `theirs`.

    A source checkout is only ever run on purpose, so it always does, and an
    installed build leaves it alone. Between builds, only a newer one: opening
    the app again, or opening an old download, must not restart or downgrade
    what is running.
    """
    if theirs is None or "source" in mine:
        return True
    if "source" in theirs:
        return False
    return _version_tuple(mine) > _version_tuple(theirs)


def outranked(path: Path) -> bool:
    """Whether the running daemon is a newer build than this one.

    Such a launch must not point the menu entry and autostart at itself.
    """
    theirs = running_build(path)
    mine = build_version()
    if not theirs or "source" in theirs or "source" in mine:
        return False
    return (_holder(path) is not None
            and _version_tuple(theirs) > _version_tuple(mine))


def take_over(path: Path) -> bool:
    """Stop the running daemon if this launch outranks it. True if it went."""
    mine, theirs = build_version(), running_build(path)
    if not should_replace(mine, theirs):
        return False
    pid = _holder(path)
    if pid is None:
        return False
    log(f"[DAEMON] {mine} is replacing {theirs or 'an older build'} "
        f"(pid {pid})")
    try:
        # TerminateProcess on Windows, a request elsewhere.
        os.kill(pid, signal.SIGTERM)
        if _wait_for_exit(pid, timeout=STOP_S):
            return True
        if sys.platform != "win32":
            # Weeks-old daemons can be wedged, which is when this matters.
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError as e:
        log(f"[DAEMON] could not stop daemon {pid}: {e}")
        return False
    return _wait_for_exit(pid, timeout=KILL_S)


def _holder(path: Path) -> int | None:
    """The running daemon's pid, only where it is safe to signal it."""
    if sys.platform == "win32":
        pid = daemon_pid()          # believed only while the mutex is held
    else:
        try:
            pid = int(_lines(path)[0])
        except (IndexError, ValueError):
            return None
        # A pid can be stale and reused: the holder has this file open.
        if not _has_open(pid, path):
            return None
    if pid in (None, os.getpid(), os.getppid()) or pid <= 1:
        return None
    return pid


def _has_open(pid: int, path: Path) -> bool:
    try:
        with os.scandir(f"/proc/{pid}/fd") as entries:
            for entry in entries:
                try:
                    if os.path.samefile(entry.path, path):
                        return True
                except OSError:
                    continue
    except OSError:
        pass
    return False


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").strip().splitlines()
    except (OSError, UnicodeDecodeError):
        return []
