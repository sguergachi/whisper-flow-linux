"""Reading and writing the .env settings file.

Settings are plain KEY=value lines, hand-editable and shared between the
daemon, the CLI and the settings window. Writes are surgical: existing lines
keep their place and their comments, keys being removed disappear, new keys
append at the end, and the file is replaced atomically so a crash mid-write
cannot leave it half-written.
"""

import contextlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

_write_lock = threading.Lock()


@contextlib.contextmanager
def _only_writer(path: Path):
    """One reader-then-writer at a time, across the daemon and the window.

    Without it two saves at once lost one of them. Best effort: a folder that
    cannot be locked is still written to.
    """
    with _write_lock:
        handle = None
        try:
            handle = open(path.with_name(path.name + ".lock"), "a+b")
            if sys.platform == "win32":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            pass
        try:
            yield
        finally:
            if handle is not None:
                handle.close()          # which also lets the lock go


def get(path: Path, key: str) -> str | None:
    """The value of one key, or None if it is not set."""
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1]
    except OSError:
        pass
    return None


def set_values(path: Path, updates: dict[str, str | None]) -> None:
    """Apply updates to the file, preserving everything else.

    A value of None removes the key - the only way to unset something like
    MIC_DEVICE_INDEX, where an empty value would fail to parse as an int.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _only_writer(path):
        _set_values_locked(path, updates)


def _set_values_locked(path: Path, updates: dict[str, str | None]) -> None:
    lines = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip()
        if key and not line.lstrip().startswith("#") and key in remaining:
            value = remaining.pop(key)
            if value is not None:
                out.append(f"{key}={value}")
            # None: the line is dropped, unsetting the key
        else:
            out.append(line)

    for key, value in remaining.items():
        if value is not None:
            out.append(f"{key}={value}")

    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        for attempt in range(10):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                # Windows, while the other process is reading it.
                if attempt == 9:
                    raise
                time.sleep(0.02)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
