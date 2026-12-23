"""Supervises the HUD overlay subprocess.

The overlay itself lives in whisper_flow.hud_app and runs as its own process,
so that GTK - which is not thread-safe and can block on the compositor - can
never stall the audio capture loop.
"""

import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

from .logging import log
from .paths import find_wayland_socket

IS_WINDOWS = sys.platform == "win32"
# Raw values: these constants only exist on Windows, but the freeze-time
# and unit-test paths still evaluate the Windows branch under Linux.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000

# The marker the overlay writes beside its log when it is ready for orders:
# realized, and reading its pipe. Its path travels in this variable. A file
# rather than a line of output, because a windowed frozen build has no
# sys.stdout to print to - the overlay's own prints reach hud.log through a
# tee, and the temp log the daemon hands it stays empty.
READY_FILE_ENV = "WHISPER_FLOW_HUD_READY_FILE"
READY_SUFFIX = ".ready"
READY_POLL_S = 0.025
# How long anything that wants the overlay to have had its head start will wait
# for it. A cold start of the GTK runtime off a disk that has just booted has
# been seen to take over ten seconds, so this is generous - but it is a cap, not
# a promise, and whatever waits carries on without the overlay when it passes.
READY_WAIT_S = 30.0
# How long the press waits for the overlay's lock before leaving the dimmed
# pill out. See HUD.prepare.
PREPARE_LOCK_WAIT_S = 0.05

# A running overlay process is not a working one. It can be alive with its
# main loop hung, or with a window Windows has hidden, cloaked, moved off
# every screen or destroyed - and every order sent to it after that went
# into a pipe and showed nothing, for the rest of the session. So the daemon
# asks: after every show, and now and then while idle, the overlay answers a
# numbered ping from its main loop with whether the pill is really on screen
# (see hud_app.HudWindow.answer_ping), and an overlay that does not answer,
# or answers that it cannot be seen, is replaced.
#
# Where the answer is left, beside the ready marker. Kept in step with
# hud_app.PONG_SUFFIX.
PONG_SUFFIX = ".pong"
# How long a show has to be confirmed, once the overlay is ready. Longer than
# the overlay's own settle (hud_app.HEALTH_SETTLE_S) by a margin for a busy
# machine: a false alarm costs a needless restart of the overlay.
SHOW_CONFIRM_S = 3.0
# How often an idle overlay is checked, and how long it has to answer. Two
# silent checks in a row before it is replaced, so a machine that slept
# through one is not mistaken for a hung overlay.
HEARTBEAT_S = 20.0
HEARTBEAT_ANSWER_S = 5.0
HEARTBEAT_MISSES = 2
# At most this many replacements in this long. A check that is wrong on some
# machine must not turn into an overlay restarted on every press.
REPLACE_BUDGET = 4
REPLACE_WINDOW_S = 600.0
# How long an order may take to go down the pipe before the sender stops
# waiting for it. An overlay that is not reading lets the pipe fill, and a
# write into a full pipe blocks until it is read - under the supervisor's
# lock, which then held up every show, hide and shutdown behind it.
WRITE_WAIT_S = 0.25


class _OrderWriter:
    """Writes orders to one overlay's pipe from a thread of its own.

    The caller waits a moment for its line to go, which keeps the old
    behaviour - a broken pipe is reported to the very order that met it -
    and stops waiting after WRITE_WAIT_S, so a stalled overlay can delay an
    order but never wedge the daemon. A stalled one is then found by the
    health check, killed, and its blocked write fails with the pipe.
    """

    def __init__(self, process):
        import queue
        self._process = process
        self._orders = queue.Queue()
        self._broken = None
        self._stalled = False
        threading.Thread(target=self._run, daemon=True,
                         name="whisper-flow-hud-orders").start()

    def send(self, line: str) -> bool:
        if self._broken is not None:
            raise OSError(f"the pipe to the overlay is broken: {self._broken}")
        done = threading.Event()
        box = []
        self._orders.put((line, done, box))
        if self._stalled:
            return True             # queued behind one already not going
        if not done.wait(WRITE_WAIT_S):
            self._stalled = True
            log("[HUD] the overlay is not reading its orders; they are "
                "queued rather than waited for")
            return True
        if box:
            raise OSError(f"the pipe to the overlay is broken: {box[0]}")
        return True

    def _run(self):
        while True:
            line, done, box = self._orders.get()
            try:
                if self._broken is None:
                    self._process.stdin.write(line)
                    self._process.stdin.flush()
                    if self._stalled and self._orders.empty():
                        self._stalled = False
                else:
                    box.append(self._broken)
            except (OSError, ValueError, AttributeError) as e:
                self._broken = e
                box.append(e)
            finally:
                done.set()

# Kept in step with hud_app.PROCESSING_SUFFIX, and not imported from it: this
# module supervises the overlay from the daemon's process, where importing
# the overlay would pull GTK 4 in beside pystray's GTK 3.
PROCESSING_SUFFIX = ".processing"

# The marker the overlay drops beside the level file when its stop button is
# pressed, and the daemon polls while an auto-stop recording is live. The
# mirror of PROCESSING_SUFFIX: that one runs daemon -> overlay, this one
# overlay -> daemon. Kept in step with hud_app.STOP_SUFFIX.
STOP_SUFFIX = ".stop"
# The close X: cancel the dictation. Kept in step with hud_app.CANCEL_SUFFIX.
CANCEL_SUFFIX = ".cancel"
# Boost voice is on for this recording: the pill shows the boost lifting a
# quiet voice in green rather than warning about it. Daemon -> overlay, like
# PROCESSING_SUFFIX. Kept in step with hud_app.BOOST_SUFFIX.
BOOST_SUFFIX = ".boost"
# The frames' levels before echo cancelling, beside the level file: drawn
# behind the bars, so what was cancelled shows. Created by the daemon when
# echo cancelling is on, appended to by the recorder. Kept in step with
# audio.ECHO_SUFFIX and hud_app.ECHO_SUFFIX.
ECHO_SUFFIX = ".echo"


def mark_boost(level_file: str) -> None:
    """Tell the overlay Boost voice is on for this recording. Never raises."""
    if not level_file:
        return
    try:
        with open(level_file + BOOST_SUFFIX, "w") as marker:
            marker.write("1")
    except OSError as e:
        log(f"[HUD] could not mark the boost: {e}")

# Keep one overlay process alive and command it, instead of starting one per
# recording. Starting a frozen process is the largest cost between the hotkey
# and anything appearing on screen, and no amount of making our own code
# faster removes it.
#
# Windows only for now. The GTK overlay there is a Wayland layer-shell
# surface with its own lifecycle, and it already appears fast enough that
# this would be risk without reward.
RESIDENT = IS_WINDOWS


LAYER_SHELL_CANDIDATES = (
    "/usr/lib/libgtk4-layer-shell.so",
    "/usr/lib64/libgtk4-layer-shell.so",
    "/usr/lib/x86_64-linux-gnu/libgtk4-layer-shell.so",
    # Soname variants some distros ship.
    "/usr/lib/libgtk4-layer-shell.so.0",
    "/usr/lib64/libgtk4-layer-shell.so.0",
    "/usr/lib/x86_64-linux-gnu/libgtk4-layer-shell.so.0",
)


def _layer_shell_library() -> str | None:
    """Path to libgtk4-layer-shell, or None if it is not available.

    A frozen / AppImage build ships the library next to the binary (and under
    _MEIPASS/lib); prefer that so the HUD works on hosts that never installed
    gtk4-layer-shell from their package manager.
    """
    candidates = list(LAYER_SHELL_CANDIDATES)
    if getattr(sys, "frozen", False):
        base = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        for root in (base, exe_dir, os.path.join(base, "lib"),
                     os.path.join(exe_dir, "lib")):
            for name in ("libgtk4-layer-shell.so.0", "libgtk4-layer-shell.so"):
                candidates.insert(0, os.path.join(root, name))
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


class HUD:
    """Manages a HUD overlay subprocess for recording status."""

    def __init__(self):
        self._process = None
        self._log_path = None
        self._log_file = None
        # show() runs on the thread starting a recording, hide() on the one
        # handling the hotkey release. Without this, a hide landing inside
        # show()'s Popen finds no process to kill and leaks an overlay that
        # nothing will ever take down. Reentrant because show() calls hide().
        self._lock = threading.RLock()
        # When the resident overlay was started, and where it will say it is
        # ready. See wait_ready.
        self._started_at = None
        self._ready_path = None
        self._ready = False
        # Set from the moment prewarm is asked for until its process exists,
        # so that something waiting on the overlay can tell "not started yet"
        # from "will never be started".
        self._prewarming = False
        # Health checks. One at a time, because they share one answer file.
        self._ping_lock = threading.Lock()
        self._ping_seq = 0
        self._replaced = deque()
        self._budget_spent_logged = False
        self._stopped = threading.Event()
        self._heartbeat = None

    def show(self, level_file: str = "", monitor: str | None = None,
             point: tuple[int, int] | None = None,
             stop_button: bool = False):
        """Show the recording HUD overlay.

        Returns as soon as the subprocess is spawned. This runs on the path
        that starts a recording, so it must not block: any wait here delays
        the microphone opening and stalls the caller.

        Args:
            level_file: Path to a file containing audio level data (int16 values)
            monitor: Connector name of the output to show on, e.g. "DP-1"
            stop_button: Whether the overlay should offer its stop button.
                The single-press modes (auto-transcribe) end on silence, so
                they are the ones that need a mouse-visible way out.
        """
        with self._lock:
            self._show_locked(level_file, monitor, point, stop_button)

    def prepare(self, level_file: str = "", point: tuple[int, int] | None = None,
                stop_button: bool = False) -> bool:
        """Put the pill up now, dimmed, while the microphone is still opening.

        Called the moment a recording is decided on, ahead of `show`, which
        follows once the microphone is capturing and lights the same pill.
        Opening a capture stream cold on Windows takes long enough that the
        first press of a session looked like it had done nothing at all.

        Resident overlays only. One spawned per recording takes its whole
        process start to appear, so showing it early would not be early.
        True when the order was sent. Never raises.

        And never waits. This is on the path to the microphone, so it must not
        cost the microphone anything. The lock is held across the overlay's
        process start, which on a machine that scans every new process can be
        seconds, and a press that landed in that window would have sat here
        with the microphone closed for the pill to appear on a screen that
        cannot show it yet. When the lock is not free, or there is no overlay
        running to tell, the dimmed pill is simply left out: the `show` that
        follows the microphone does the same job, a moment later, and that one
        is allowed to wait.
        """
        if not RESIDENT:
            return False
        try:
            if not self._lock.acquire(timeout=PREPARE_LOCK_WAIT_S):
                log("[HUD] overlay is busy starting; the pill waits for the "
                    "microphone")
                return False
            try:
                if not self._alive():
                    # Not started, or dead. Starting one here is the
                    # microphone's wait; have one started on its own thread
                    # and let the show find it.
                    self.prewarm()
                    return False
                return self._command(
                    f"prepare {self._point_arg(point)} {int(stop_button)} "
                    f"{level_file}")
            finally:
                self._lock.release()
        except Exception as e:
            log(f"[HUD] could not prepare the overlay: {e}")
            return False

    def _alive(self) -> bool:
        """Whether a resident overlay process is running. Caller holds the lock."""
        return bool(self._process and self._process.poll() is None)

    def _overlay_env(self, level_file, monitor=None, point=None,
                     stop_button=False):
        """Environment for the overlay process."""
        env = os.environ.copy()
        if not IS_WINDOWS:
            # The overlay is a Wayland layer-shell surface; it has no X11
            # path. find_wayland_socket answers the socket the session
            # actually published - seen here as wayland-1, not the
            # wayland-0 of habit - and speaks up both when the daemon
            # started before the desktop published anything and when the
            # inherited name never existed in this session at all.
            socket = find_wayland_socket()
            if socket:
                inherited = env.get("WAYLAND_DISPLAY")
                env["WAYLAND_DISPLAY"] = socket
                if inherited:
                    log(f"[HUD] compositor socket is {socket} here, not "
                        f"{inherited!r}; adopting it")
                else:
                    log(f"[HUD] session had no compositor socket; "
                        f"using {socket}")
            env["GDK_BACKEND"] = "wayland"
        env.setdefault("NO_AT_BRIDGE", "1")
        # The pill is a few hundred pixels of 2D cairo drawing. GTK4's GPU
        # renderers spend ~450ms building a GL/Vulkan context for it before the
        # first frame; the software renderer draws it in a fraction of that.
        env.setdefault("GSK_RENDERER", "cairo")
        # Keep the script's own directory off sys.path: this package ships a
        # logging.py that would otherwise shadow the standard library's.
        env["PYTHONSAFEPATH"] = "1"
        # gtk4-layer-shell must be loaded ahead of libwayland-client or it
        # cannot intercept surface creation, and the window silently falls
        # back to an ordinary toplevel.
        preload = None if IS_WINDOWS else _layer_shell_library()
        if preload:
            existing = env.get("LD_PRELOAD", "")
            env["LD_PRELOAD"] = f"{preload}:{existing}" if existing else preload
        if level_file:
            env["WHISPER_FLOW_HUD_LEVEL_FILE"] = level_file
        if stop_button:
            # Per-recording overlays - every non-Windows one - are told
            # everything through the environment; resident overlays are told
            # through the show command instead.
            env["WHISPER_FLOW_HUD_STOP_BUTTON"] = "1"
        if monitor:
            env["WHISPER_FLOW_HUD_MONITOR"] = monitor
        if point:
            # Only a placement hint: a malformed one must never stop the HUD
            # from appearing, it just falls back to the first monitor.
            try:
                env["WHISPER_FLOW_HUD_POINT"] = f"{int(point[0])},{int(point[1])}"
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        return env

    @staticmethod
    def _point_arg(point) -> str:
        """The point for a show command, or "-" when there is not one."""
        try:
            return f"{int(point[0])},{int(point[1])}"
        except (TypeError, ValueError, IndexError, KeyError):
            return "-"

    def _show_locked(self, level_file, monitor, point, stop_button):
        # A resident overlay is already running and already built; showing it
        # is a message down a pipe rather than a process start. Everything
        # below - spawning, loading Python, creating a window - is what made
        # the overlay take a visible moment to appear on Windows.
        #
        # The point goes with it, per recording. A resident overlay outlives
        # every recording and is started before there is one, so its
        # environment carries no point at all: it picked the first monitor at
        # startup and stayed there for the rest of the session, wherever the
        # user was actually typing. Only an overlay spawned per recording can
        # be told this through the environment, because only it is built per
        # recording. The stop button travels with the show, for the same
        # reason: which mode is recording is decided per recording.
        if RESIDENT and self._command(
                f"show {self._point_arg(point)} {int(stop_button)} {level_file}"):
            self._confirm_later(level_file, point, stop_button)
            return
        self.hide()

        env = self._overlay_env(level_file, monitor, point, stop_button)
        # Launched by path rather than with -m: importing the package would
        # pull in the daemon and with it pystray's GTK 3, and one process
        # cannot hold both GTK 3 and the overlay's GTK 4.
        argv = self._overlay_command()

        fd, self._log_path = tempfile.mkstemp(suffix=".log", prefix="whisper-flow-hud-")
        os.close(fd)

        try:
            self._log_file = open(self._log_path, "a")
            # setsid groups the child on POSIX so the whole overlay can be
            # signalled; Windows has no equivalent and no such argument.
            # CREATE_NO_WINDOW: source runs launch python.exe (console); the
            # frozen exe is windowed and the flag is a no-op there.
            if IS_WINDOWS:
                extra = {"creationflags":
                         CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW}
            else:
                extra = {"preexec_fn": os.setsid}
            self._process = subprocess.Popen(
                argv,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                env=env,
                **extra,
            )
        except Exception as e:
            log(f"[HUD] Failed to spawn overlay {argv}: {e}")
            self._cleanup_files()
            return
        # Watch the overlay's lifetime so a crash (blur claim, GLib assert,
        # missing layer-shell) leaves a trace in the daemon log instead of
        # vanishing into a temp file nobody reads.
        threading.Thread(
            target=self._watch_overlay_exit, args=(self._process, self._log_path),
            daemon=True, name="whisper-flow-hud-watcher").start()

    def _watch_resident_exit(self, process, log_path) -> None:
        """_watch_overlay_exit for a resident overlay, polled.

        Polled rather than waited on: a wait from another thread races the
        supervisor's own polls of the same process for its exit status.
        Windows has no status to race for, so there it simply waits.
        """
        if sys.platform == "win32":
            self._watch_overlay_exit(process, log_path)
            return
        while process.poll() is None:
            if self._stopped.wait(0.5):
                return
        self._watch_overlay_exit(process, log_path)

    def _watch_overlay_exit(self, process, log_path) -> None:
        """Log an unexpected overlay exit (crash) with its output tail."""
        try:
            code = process.wait()
        except Exception:
            return
        if code in (0, None):
            return
        with self._lock:
            if self._process is not process:
                return  # intentionally hidden, shut down, or superseded
            tail = ""
            if log_path:
                try:
                    with open(log_path, encoding="utf-8", errors="replace") as output:
                        tail = output.read().strip()[-1500:]
                except OSError:
                    pass
        log(f"[HUD] overlay exited with code {code}")
        if tail:
            log(f"[HUD] overlay output at exit:\n{tail}")

    def crash_log(self) -> str:
        """Whatever the overlay printed before dying, for a failure report.

        The overlay is a separate process writing to a temp file that is
        normally deleted, so without this a crashing HUD is indistinguishable
        from one that simply did not appear.
        """
        try:
            if self._process and self._process.poll() not in (None, 0):
                path = self._log_path
                if path and os.path.exists(path):
                    text = open(path, encoding="utf-8", errors="replace").read().strip()
                    if text:
                        return (f"overlay exited {self._process.poll()}\n"
                                + text[-2000:])
                return f"overlay exited {self._process.poll()} with no output"
        except Exception as e:
            return f"could not read the overlay log: {e}"
        return ""

    @staticmethod
    def _overlay_command() -> list[str]:
        """How to launch the overlay, source tree or frozen build.

        A frozen build has no source files and sys.executable is the app
        itself, so the overlay ships as its own executable beside it.
        One GTK4 overlay on every platform: Wayland layer-shell on Linux,
        an undecorated DWM-styled window on Windows.
        """
        if getattr(sys, "frozen", False):
            # The same binary, told to be the overlay. One executable ships,
            # so there is no question about which one to run.
            return [sys.executable, "--hud"]
        return [sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "hud_app.py")]

    def prewarm(self) -> None:
        """Start the resident overlay now, so the first press is fast too.

        Without this it starts on the first recording, which means the first
        press of a session still pays process startup - the very cost the
        resident overlay exists to avoid. The daemon runs from login, so
        doing it here means the overlay has been ready for a long time by
        the time anyone dictates.

        On a thread: starting a process is quick, but the overlay taking
        longer to appear must not hold up the tray icon.
        """
        if not RESIDENT:
            return
        # No lock: this is called from the thread that is building the daemon
        # and from the one starting a recording, and the lock is held across
        # a process start. A racing read is fine - the worst it does is start
        # a thread that finds the overlay already there.
        process = self._process
        if self._prewarming or (process and process.poll() is None):
            return                      # started, or on its way
        # Set before the thread exists, so that whatever waits on the overlay
        # in the instant before it has been spawned does not read that as
        # there never being one.
        self._prewarming = True

        def work():
            started = False
            process_started = None
            try:
                with self._lock:
                    started = self._resident_process() is not None
                    process_started = self._process
            except Exception as e:
                log(f"[HUD] could not pre-start the overlay: {e}")
            finally:
                self._prewarming = False
            if not started:
                return
            # Outside the lock: this is a wait, and anything that wants to
            # command the overlay must not queue behind it.
            try:
                if self.wait_ready(READY_WAIT_S):
                    log(f"[HUD] overlay ready, "
                        f"{time.monotonic() - self._started_at:.1f}s "
                        f"after it was started")
                else:
                    log("[HUD] overlay started but has not said it is ready")
                    self._retire_if_wedged(process_started)
            except Exception as e:
                log(f"[HUD] could not wait for the overlay: {e}")

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-hud-prewarm").start()

    def _retire_if_wedged(self, process) -> None:
        """Kill an overlay that never became ready, so the next order starts
        a fresh one.

        A slow cold start is allowed twice the usual wait. Past that it is not
        loading, it is stuck - in a window call, in a driver - and left alone
        it never answers: orders pile up in the pipe until a write blocks
        under the lock, and every later hide, processing and shutdown blocks
        behind it. Killed, the next command finds a dead process and starts
        another.
        """
        try:
            if process is None or process.poll() is not None:
                return
            if self.wait_ready(READY_WAIT_S):
                return
            with self._lock:
                if self._process is not process or process.poll() is not None:
                    return
                log("[HUD] overlay never became ready; replacing it")
                try:
                    process.kill()
                except Exception:
                    pass
        except Exception as e:
            log(f"[HUD] could not retire a wedged overlay: {e}")

    def wait_ready(self, timeout: float = READY_WAIT_S) -> bool:
        """Wait until the resident overlay can take orders. True when it can.

        Started is not ready. Popen returning says a process exists; the
        overlay then loads the GTK runtime, builds its window and styles it,
        and until that is done everything sent to it sits in the pipe. The
        daemon used to log "overlay ready" at the first of those, which says
        nothing about when the pill can actually appear.

        Returns False without waiting out the timeout when there is nothing to
        wait for - not resident, no overlay started or on its way, or one that
        died. Safe to call from any thread, and takes no lock: a wait that
        held it would be the thing that blocks the press.
        """
        if not RESIDENT:
            return True
        deadline = time.monotonic() + timeout
        while True:
            process, path = self._process, self._ready_path
            if process is None:
                if not self._prewarming:
                    return False
            elif process.poll() is not None:
                return False
            elif self._ready or (path and os.path.exists(path)):
                self._ready = True
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(READY_POLL_S)

    # ------------------------------------------------------ health checks
    def _confirm_later(self, level_file, point, stop_button) -> None:
        """Check, off this thread, that the show just sent was seen.

        Only once the daemon has started the health checks, and only for an
        overlay this supervisor started and can ask: one with a ready
        marker. Never blocks the caller, which is the recording.
        """
        process, path = self._process, self._ready_path
        if self._heartbeat is None or not path or process is None:
            return
        threading.Thread(
            target=self._confirm_shown,
            args=(process, level_file, point, stop_button),
            daemon=True, name="whisper-flow-hud-confirm").start()

    def _confirm_shown(self, process, level_file, point, stop_button) -> None:
        try:
            # A show sent before the overlay was ready waits in its pipe; the
            # check starts from when it could have been carried out. One that
            # never gets ready is _retire_if_wedged's to deal with.
            if not self.wait_ready(READY_WAIT_S):
                return
            status = self._ping(process, SHOW_CONFIRM_S)
            if (status is None and process.poll() is None
                    and self._process is process):
                # Silence gets a second, longer chance. A loaded machine -
                # the first press, while the speech model is read off the
                # disk - can keep a working overlay from answering, and
                # replacing a working overlay costs a cold start, which is
                # slower than waiting. "bad" is an answer, and is acted on
                # at once.
                status = self._ping(process, SHOW_CONFIRM_S * 2)
            if status in ("ok", "busy") or self._process is not process:
                # Busy: another check holds the line to the overlay, and a
                # hung or broken one fails that check instead.
                return
            if process.poll() is not None:
                reason = f"the overlay exited ({process.poll()})"
            elif status is None:
                reason = "the overlay did not answer"
            else:
                reason = status.removeprefix("bad ").strip() or status
            self._replace(process, reason,
                          reshow=(level_file, point, stop_button))
        except Exception as e:
            log(f"[HUD] could not confirm the pill was shown: {e}")

    def _ping(self, process, timeout: float, wait_for_turn: bool = True):
        """Ask `process` whether the pill is on screen.

        Returns its answer - "ok" or "bad <why>" - or None when none came:
        the process is gone, the pipe is broken, or its main loop did not
        get to the question in time. "busy" when another check was still
        waiting for its answer: they share one answer file, so they take
        turns, and a turn not had is not a failure.
        """
        if not self._ping_lock.acquire(timeout=timeout if wait_for_turn
                                       else 0):
            return "busy"
        try:
            path = self._ready_path
            if not path:
                return None
            pong = path + PONG_SUFFIX
            self._ping_seq += 1
            seq = str(self._ping_seq)
            with self._lock:
                if self._process is not process or process.poll() is not None:
                    return None
                try:
                    self._write(process, f"ping {seq}\n")
                except (OSError, ValueError, AttributeError):
                    return None
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    return None
                try:
                    with open(pong, encoding="utf-8", errors="replace") as f:
                        answer = f.read()
                except OSError:
                    answer = ""
                answered, _, status = answer.partition(" ")
                if answered == seq:
                    return status.strip() or "ok"
                time.sleep(READY_POLL_S)
            return None
        finally:
            self._ping_lock.release()

    def _replace(self, process, reason: str, reshow=None) -> bool:
        """Kill an overlay that cannot show the pill and start another.

        `reshow` is the show it failed - (level file, point, stop button) -
        and is sent again to the new overlay while that recording is still
        going, so this press gets its pill too, late, rather than none.
        """
        with self._lock:
            if self._process is not process:
                return False            # already replaced, or shut down
            if self._stopped.is_set():
                return False
            now = time.monotonic()
            while self._replaced and now - self._replaced[0] > REPLACE_WINDOW_S:
                self._replaced.popleft()
            if len(self._replaced) >= REPLACE_BUDGET:
                if not self._budget_spent_logged:
                    self._budget_spent_logged = True
                    log(f"[HUD] the overlay failed its check again "
                        f"({reason}); it has been replaced "
                        f"{len(self._replaced)} times in "
                        f"{REPLACE_WINDOW_S / 60:.0f} minutes, so it is left "
                        f"as it is for now")
                return False
            self._replaced.append(now)
            self._budget_spent_logged = False
            log(f"[HUD] the pill cannot be seen ({reason}); replacing the "
                f"overlay")
            try:
                process.kill()
            except Exception:
                pass
            self._process = None        # the exit watcher stays quiet
            self._cleanup_files()
            level_file = reshow[0] if reshow else ""
            if level_file and os.path.exists(level_file):
                level_file, point, stop_button = reshow
                self._show_locked(level_file, None, point, stop_button)
                if os.path.exists(level_file + PROCESSING_SUFFIX):
                    self._command("processing")
            else:
                self._resident_process()
        return True

    def _wait_ready_in_background(self) -> None:
        """Log when a replacement is ready, and retire it if it never is."""
        process = self._process

        def work():
            if self.wait_ready(READY_WAIT_S):
                log(f"[HUD] overlay ready, "
                    f"{time.monotonic() - (self._started_at or 0):.1f}s "
                    f"after it was started")
            elif process is not None and process is self._process:
                log("[HUD] overlay started but has not said it is ready")
                self._retire_if_wedged(process)

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-hud-replaced").start()

    def start_health_checks(self) -> None:
        """Begin checking the idle overlay. The daemon calls this once, when
        it starts running; nothing else does, so a supervisor built for a
        test never starts overlays behind it."""
        if not RESIDENT or self._heartbeat is not None or self._stopped.is_set():
            return
        self._heartbeat = threading.Thread(
            target=self._heartbeat_loop, daemon=True,
            name="whisper-flow-hud-heartbeat")
        self._heartbeat.start()

    def _heartbeat_loop(self) -> None:
        """Keep a working overlay waiting for the next press.

        A press that finds the overlay dead starts one and waits a cold start
        for its pill - seconds, long enough that a short dictation is over
        before anything appears. Finding out between presses means the next
        one is served by an overlay that is already up. Silence is only held
        against it twice in a row: a check the machine slept through is not
        a hang.
        """
        misses = 0
        while not self._stopped.wait(HEARTBEAT_S):
            if not RESIDENT:
                return
            try:
                process = self._process
                if process is None or process.poll() is not None:
                    misses = 0
                    if self._prewarming:
                        continue
                    if process is not None:
                        log(f"[HUD] the overlay exited ({process.poll()}) "
                            f"between recordings; starting another")
                    if self._replace_dead(process):
                        self.prewarm()
                    continue
                if not self.wait_ready(0):
                    continue            # still starting: not ours to judge
                status = self._ping(process, HEARTBEAT_ANSWER_S,
                                    wait_for_turn=False)
                if status == "busy":
                    continue            # a show is being confirmed
                if status == "ok":
                    misses = 0
                    continue
                if status is None:
                    if process.poll() is not None:
                        continue        # dealt with on the next beat
                    misses += 1
                    if misses < HEARTBEAT_MISSES:
                        continue
                    reason = (f"the overlay has not answered "
                              f"{misses} checks in a row")
                else:
                    reason = status.removeprefix("bad ").strip() or status
                misses = 0
                self._replace(process, reason)
            except Exception as e:
                log(f"[HUD] overlay health check failed: {e}")

    def _replace_dead(self, process) -> bool:
        """Count a dead overlay against the budget. True to start another."""
        with self._lock:
            if self._process is not process or self._stopped.is_set():
                return False
            now = time.monotonic()
            while self._replaced and now - self._replaced[0] > REPLACE_WINDOW_S:
                self._replaced.popleft()
            if len(self._replaced) >= REPLACE_BUDGET:
                return False
            self._replaced.append(now)
            self._discard_resident()
            return True

    def _command(self, line: str) -> bool:
        """Send one order to a resident overlay. False if there is not one.

        Starts one if there is none - after a crash, or before prewarm has
        finished - so a missing overlay costs one slow press rather than
        being permanently absent.
        """
        for attempt in (1, 2):
            process = self._resident_process()
            if not process:
                return False
            try:
                return self._write(process, f"{line}\n")
            except (OSError, ValueError, AttributeError):
                # AttributeError: an overlay spawned per recording has no
                # stdin to write to. It is not a resident one and cannot be
                # commanded; the caller falls back to another route.
                # It died between the check and the write. Drop it and let
                # the second attempt start a fresh one.
                log(f"[HUD] resident overlay went away on attempt {attempt}")
                self._discard_resident()
        return False

    @staticmethod
    def _write(process, line: str) -> bool:
        """One order down the pipe. Raises as a write would when it broke."""
        writer = getattr(process, "_wf_writer", None)
        if writer is not None:
            return writer.send(line)
        process.stdin.write(line)
        process.stdin.flush()
        return True

    def _resident_process(self):
        """The live overlay process, started if it is not running."""
        if self._process and self._process.poll() is None:
            return self._process
        self._discard_resident()

        env = self._overlay_env("")
        env["WHISPER_FLOW_HUD_RESIDENT"] = "1"
        self._ready = False
        self._ready_path = None
        try:
            # Inside the guard, not before it. Making the log file is as able
            # to fail as starting the process is - a full disk fails here
            # first - and this runs on the recording path, where an exception
            # escaping is not a missing overlay but a wedged daemon.
            fd, self._log_path = tempfile.mkstemp(
                suffix=".log", prefix="whisper-flow-hud-")
            os.close(fd)
            self._log_file = open(self._log_path, "a")
            self._ready_path = self._log_path + READY_SUFFIX
            env[READY_FILE_ENV] = self._ready_path
            # Above normal on Windows. The overlay starts while the speech
            # model is being read off the disk, the settings window is being
            # built and the audio system is being probed, and it is the one of
            # them somebody is waiting to see. It is idle between recordings,
            # so the class costs nothing then, and while one is under way it
            # keeps the waveform moving beside a transcriber that is not.
            flags = (CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
                     | ABOVE_NORMAL_PRIORITY_CLASS if IS_WINDOWS else 0)
            self._started_at = time.monotonic()
            self._process = subprocess.Popen(
                self._overlay_command(),
                stdin=subprocess.PIPE,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                # UTF-8 on both ends of the pipe. The default is the locale's
                # code page, and a profile folder or a microphone name outside
                # it made every write raise - read here as "the overlay went
                # away", so each recording spawned a fresh overlay instead.
                encoding="utf-8",
                errors="replace",
                creationflags=flags,
            )
            self._process._wf_writer = _OrderWriter(self._process)
        except Exception as e:
            log(f"[HUD] could not start the resident overlay: {e}")
            self._process = None
            self._cleanup_files()
            return None
        process = self._process
        # Its crash reaches the daemon's log, not only hud.log.
        threading.Thread(
            target=self._watch_resident_exit, args=(process, self._log_path),
            daemon=True, name="whisper-flow-hud-watcher").start()
        # And one that never gets ready is retired, whoever started it.
        # prewarm watches the ones it starts itself; every other start - a
        # show after a crash, a toast, a processing order - had nothing
        # watching it, and a start that hung stayed hung for the session.
        if not self._prewarming:
            self._wait_ready_in_background()
        return process

    def _discard_resident(self):
        """Forget a dead overlay without touching a live one."""
        if self._process and self._process.poll() is None:
            return
        self._process = None
        self._cleanup_files()

    def shutdown(self):
        """Stop the overlay for good. Called when the daemon exits.

        Closing stdin is the ordinary path: the overlay reads end of stream
        and leaves. That is also the safety net if the daemon dies without
        calling this - the pipe closes either way, so a resident overlay
        cannot be stranded on screen.
        """
        self._stopped.set()
        with self._lock:
            process = self._process
            self._process = None
            if not process:
                return
            # Closed from a thread of its own: closing waits for any write
            # still in progress, and one into a pipe the overlay stopped
            # reading never finishes - the daemon could not exit. If the
            # overlay has not left in time it is killed, which fails that
            # write and lets the close through.
            threading.Thread(target=self._close_quietly,
                             args=(getattr(process, "stdin", None),),
                             daemon=True,
                             name="whisper-flow-hud-close").start()
            try:
                process.wait(timeout=3)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            self._cleanup_files()

    @staticmethod
    def _close_quietly(stream) -> None:
        try:
            if stream:
                stream.close()
        except Exception:
            pass

    def processing(self, level_file: str = ""):
        """Keep the overlay up, now saying the transcript is being worked out.

        Both routes, because the two platforms are told things differently: a
        resident overlay takes an order down its pipe, and one spawned per
        recording has no pipe at all, so it is left a marker beside the level
        file it already polls.

        The marker is written whichever route worked. It costs nothing, and
        an overlay that restarts mid-dictation - after a crash, say - then
        comes back into the state the dictation is actually in.
        """
        if level_file:
            try:
                with open(level_file + PROCESSING_SUFFIX, "w") as marker:
                    marker.write("1")
            except OSError as e:
                log(f"[HUD] could not mark processing: {e}")
        with self._lock:
            if RESIDENT:
                self._command("processing")

    @staticmethod
    def clear_processing(level_file: str = ""):
        """Remove the marker, so the next recording does not inherit it."""
        if not level_file:
            return
        try:
            os.unlink(level_file + PROCESSING_SUFFIX)
        except OSError:
            pass

    @staticmethod
    def clear_stop_marker(level_file: str = ""):
        """Remove the stop-request marker, so the next recording does not
        end the instant it starts because of a stale one - and the boost
        marker, which belongs to this recording only."""
        if not level_file:
            return
        for suffix in (STOP_SUFFIX, CANCEL_SUFFIX, BOOST_SUFFIX, ECHO_SUFFIX):
            # The overlay reads the echo levels every poll, and Windows will
            # not delete a file somebody has open: a moment's retry, as for
            # the level file itself.
            for _ in range(10):
                try:
                    os.unlink(level_file + suffix)
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.02)

    def toast(self, text: str) -> None:
        """Show a short text label in the capsule for a few seconds.

        For moments with no recording to show - a microphone switch, not a
        dictation. A resident overlay takes the order down its pipe; one
        spawned per recording cannot be commanded, so a dedicated overlay
        is spawned that quits itself. Never raises.
        """
        text = (text or "").strip()
        if not text:
            return
        try:
            with self._lock:
                if RESIDENT:
                    if not self._command(f"toast {text}"):
                        log("[HUD] no resident overlay for the toast")
                    return
                env = self._overlay_env("")
                env["WHISPER_FLOW_HUD_TEXT"] = text
                subprocess.Popen(
                    self._overlay_command(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    **({} if IS_WINDOWS else {"preexec_fn": os.setsid}),
                )
        except Exception as e:
            log(f"[HUD] could not show the toast: {e}")

    def hide(self):
        """Hide the recording HUD overlay."""
        with self._lock:
            # Only one with a pipe: an overlay spawned per recording, as the
            # fallback when a resident one could not start, has none, and
            # "commanding" it failed quietly and left it on screen.
            if (RESIDENT and self._process and self._process.poll() is None
                    and getattr(self._process, "stdin", None) is not None):
                self._command("hide")
                return
            self._hide_locked()

    def _hide_locked(self):
        if self._process:
            proc = self._process
            self._process = None
            try:
                if IS_WINDOWS:
                    proc.terminate()
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass
            # Do not wait here. This runs on the thread dispatching hotkey
            # callbacks, and the overlay takes a fade to exit; blocking would
            # hold up every press that lands during it. Reap in the background
            # so the child does not linger as a zombie.
            threading.Thread(
                target=self._reap, args=(proc,), daemon=True,
                name="whisper-flow-hud-reap",
            ).start()
        self._cleanup_files()

    @staticmethod
    def _reap(proc):
        """Collect the exited overlay, forcing it if the fade never finishes."""
        try:
            proc.wait(timeout=3)
        except Exception:
            try:
                if IS_WINDOWS:
                    proc.kill()
                else:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=2)
            except Exception:
                pass

    def _cleanup_files(self):
        """Close and remove the temp files backing the HUD subprocess."""
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._log_path:
            ready = self._log_path + READY_SUFFIX
            for path in (self._log_path, ready, ready + PONG_SUFFIX,
                         ready + PONG_SUFFIX + ".tmp"):
                try:
                    os.unlink(path)
                except OSError:
                    pass
            self._log_path = None
        self._ready_path = None
        self._ready = False


# An overlay started before the daemon exists. See start_early.
_early: "HUD | None" = None


def start_early() -> None:
    """Start the resident overlay as the process begins, not once it is built.

    The overlay is the slowest thing the user waits on - a process start and
    a cold load of the GTK runtime - and nothing it needs is the daemon's.
    But it used to be started from inside the daemon, and the daemon is not
    ready to start anything until its modules are imported and its three
    WhisperFlow instances are built, each with its own PortAudio and its own
    scan of every audio device. All of that ran first, with the overlay not
    yet begun. Starting it before any of it means the two load at once.

    `take_early` hands the supervisor over to the daemon when it is built, so
    there is one overlay and one owner. Never raises; does nothing where the
    overlay is not resident.
    """
    global _early
    if not RESIDENT or _early is not None:
        return
    try:
        overlay = HUD()
        overlay.prewarm()
        _early = overlay
    except Exception as e:
        log(f"[HUD] could not start the overlay early: {e}")


def take_early() -> "HUD | None":
    """The overlay start_early began, once; None if there is not one."""
    global _early
    overlay, _early = _early, None
    return overlay
