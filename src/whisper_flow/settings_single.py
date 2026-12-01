"""One settings window at a time, whichever process made it.

The daemon remembers the settings process it started, and that was the whole
of the guard: a second click raised that one. It knew nothing of any other.
Save restarts the daemon from inside the settings window, and the window is
deliberately left open across the restart - so the new daemon has no memory of
it, and the next tray click started a second window beside the first. A window
opened by hand (`whisper-flow settings`) was invisible to the daemon the same
way.

So the window itself says it exists. While one is on screen it holds a lock
file in the config directory and refreshes it every second or so; anyone who
wants a settings window - the daemon, a second process, a prewarmed one being
shown - first looks for a live lock, and if there is one asks its owner to come
to the front instead of making another.

No sockets and no process ids to trust: a lock is alive if it was refreshed
moments ago. A pid alone says nothing once the number is reused, and a window
that crashed would otherwise keep every later one out until a reboot.

Plain Python on purpose. The daemon imports this and cannot import GTK 4
beside pystray's GTK 3.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

LOCK_NAME = "settings-window.lock"
RAISE_NAME = "settings-window.raise"

# A lock not refreshed for this long belongs to a window that is gone. The
# owner refreshes every HEARTBEAT_S, so this tolerates several missed beats -
# a busy GTK loop, a laptop waking - before a second window is allowed.
STALE_AFTER_S = 5.0
HEARTBEAT_S = 0.5


def _lock(config_dir) -> Path:
    return Path(config_dir) / LOCK_NAME


def _raise_file(config_dir) -> Path:
    return Path(config_dir) / RAISE_NAME


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def owner(config_dir, ignore_pid: int | None = None) -> int | None:
    """Pid of the process whose settings window is on screen, if any.

    None when there is no lock, when it has gone stale, or when it is the
    caller's own (`ignore_pid`).
    """
    path = _lock(config_dir)
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return None
    if age > STALE_AFTER_S:
        return None
    pid = _read_pid(path)
    if pid is None or pid == ignore_pid:
        return None
    return pid


def claim(config_dir, pid: int | None = None) -> bool:
    """Take the lock for this process. False when another window holds it.

    Taking it again when it is already ours just refreshes it, so showing an
    open window twice is harmless.
    """
    pid = os.getpid() if pid is None else pid
    path = _lock(config_dir)
    if owner(config_dir, ignore_pid=pid) is not None:
        return False
    try:
        Path(config_dir).mkdir(parents=True, exist_ok=True)
        if _read_pid(path) == pid:
            os.utime(path)
            return True
        # Exclusive creation, so two processes claiming in the same moment
        # cannot both succeed. A stale lock is removed first.
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        except FileExistsError:
            return False        # lost the race to another window
        try:
            os.write(fd, str(pid).encode("ascii"))
        finally:
            os.close(fd)
        return True
    except OSError:
        # A lock that cannot be written must never stop settings opening:
        # the window is worth more than the guarantee. This includes a
        # directory that cannot be made - which on Windows says
        # FileExistsError when a file is in the way, so only the exclusive
        # create above may read that as a lost race.
        return True


def heartbeat(config_dir, pid: int | None = None) -> None:
    """Refresh our lock so it reads as alive. Never raises."""
    pid = os.getpid() if pid is None else pid
    path = _lock(config_dir)
    try:
        if _read_pid(path) == pid:
            os.utime(path)
    except OSError:
        pass


def release(config_dir, pid: int | None = None) -> None:
    """Give the lock up, if it is ours. Never raises."""
    pid = os.getpid() if pid is None else pid
    path = _lock(config_dir)
    try:
        if _read_pid(path) == pid:
            path.unlink()
    except OSError:
        pass


def request_raise(config_dir) -> bool:
    """Ask the window that holds the lock to come to the front.

    True when there was one to ask. The owner notices on its next heartbeat.
    """
    if owner(config_dir) is None:
        return False
    try:
        _raise_file(config_dir).write_text(repr(time.time()), encoding="utf-8")
    except OSError:
        return False
    return True


def raise_requested(config_dir, seen: float) -> float | None:
    """The time of a raise request newer than `seen`, or None."""
    try:
        stamp = _raise_file(config_dir).stat().st_mtime_ns / 1e9
    except OSError:
        return None
    return stamp if stamp > seen else None
