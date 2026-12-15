"""Logging utilities for whisper-flow.

Lines are always kept in a small ring buffer, whether or not logging is
switched on. Printing is the part that is optional; remembering is not.

The frozen Windows build runs with console=False, so anything printed there
goes nowhere at all. Without this buffer a failure notification could say
that something went wrong but never what, which is as useful as silence when
the report has to travel through a person.
"""

import threading
from collections import deque
from datetime import datetime

# Global logging state
_logging_enabled = False

# Enough to cover a whole recording attempt and the startup before it, and
# small enough to paste into a message.
_RING_SIZE = 300
_ring: deque[str] = deque(maxlen=_RING_SIZE)
_ring_lock = threading.Lock()


def set_logging_enabled(enabled: bool):
    """Set whether logging is enabled globally."""
    global _logging_enabled
    _logging_enabled = enabled


def log(*args, **kwargs):
    """Record a line, and print it when logging is enabled."""
    try:
        line = " ".join(str(a) for a in args)
        with _ring_lock:
            _ring.append(f"{datetime.now():%H:%M:%S} {line}")
    except Exception:
        pass                    # logging must never be the thing that fails
    if not _logging_enabled:
        return
    try:
        print(*args, **kwargs, flush=True)
    except UnicodeEncodeError:
        # A Windows console defaults to a code page that cannot represent the
        # arrows and check marks these messages carry, and the exception
        # propagated into whatever was logging - the watchdog thread, in the
        # case that surfaced this.
        safe = [str(a).encode("ascii", "replace").decode("ascii") for a in args]
        try:
            print(*safe, **kwargs, flush=True)
        except Exception:
            pass
    except Exception:
        pass                    # logging is never the thing that fails


def recent_log(limit: int = 80) -> str:
    """The most recent lines, oldest first, for a failure report."""
    with _ring_lock:
        lines = list(_ring)
    return "\n".join(lines[-limit:])


def clear_log() -> None:
    """Drop what has been recorded. Only tests should need this."""
    with _ring_lock:
        _ring.clear()


def write_crash_report(body: str) -> str | None:
    """Persist a startup crash where the next launch can find it.

    The frozen Windows build has no console, and the tray never starts when
    startup itself fails, so an in-memory ring buffer dies with the process
    and the user sees only "it doesn't launch". A file survives. Returns
    the path written, or None when even that failed. Never raises.
    """
    try:
        from pathlib import Path

        path = Path.home() / ".config" / "whisper-flow" / "startup-crash.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        path.write_text(
            f"whisper-flow startup crash, {stamp}\n\n{body}\n", encoding="utf-8"
        )
        return str(path)
    except Exception:
        return None


def _stage_path():
    from pathlib import Path

    return Path.home() / ".config" / "whisper-flow" / "startup-stages.log"


def reset_stage_log() -> None:
    """Start a fresh startup transcript. Never raises."""
    try:
        path = _stage_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    except Exception:
        pass


def trace_stage(name: str) -> None:
    """Append one timestamped line to the startup transcript.

    The transcript is the instrument for "it doesn't launch": each stage
    of daemon startup records itself as it happens, so a hang, a silent
    early exit, or a tray failure shows up as the last line in the file.
    Never raises.
    """
    try:
        log(f"[DAEMON] stage: {name}")
        with open(_stage_path(), "a", encoding="utf-8") as fh:
            fh.write(f"{datetime.now():%H:%M:%S} {name}\n")
    except Exception:
        pass


def last_stage(since: float | None = None) -> str | None:
    """The last line of the startup transcript, without its time, or None.

    `since` (a time.time()) ignores a transcript last written before then:
    an old daemon's stages say nothing about a new one that never got as
    far as starting its own. Never raises.
    """
    try:
        path = _stage_path()
        if since is not None and path.stat().st_mtime < since - 1.0:
            return None
        lines = [line.strip() for line in
                 path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip()]
    except Exception:
        return None
    if not lines:
        return None
    stamp, _, rest = lines[-1].partition(" ")
    return rest or stamp
