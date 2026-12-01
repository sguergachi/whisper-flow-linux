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

from .logging import log
from .paths import find_wayland_socket

IS_WINDOWS = sys.platform == "win32"
# Raw values: these constants only exist on Windows, but the freeze-time
# and unit-test paths still evaluate the Windows branch under Linux.
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000

# Kept in step with hud_app.PROCESSING_SUFFIX, and not imported from it: this
# module supervises the overlay from the daemon's process, where importing
# the overlay would pull GTK 4 in beside pystray's GTK 3.
PROCESSING_SUFFIX = ".processing"

# The marker the overlay drops beside the level file when its stop button is
# pressed, and the daemon polls while an auto-stop recording is live. The
# mirror of PROCESSING_SUFFIX: that one runs daemon -> overlay, this one
# overlay -> daemon. Kept in step with hud_app.STOP_SUFFIX.
STOP_SUFFIX = ".stop"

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
        """
        if not RESIDENT:
            return False
        try:
            with self._lock:
                return self._command(
                    f"prepare {self._point_arg(point)} {int(stop_button)} "
                    f"{level_file}")
        except Exception as e:
            log(f"[HUD] could not prepare the overlay: {e}")
            return False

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

        def work():
            try:
                with self._lock:
                    if self._resident_process():
                        log("[HUD] overlay ready")
            except Exception as e:
                log(f"[HUD] could not pre-start the overlay: {e}")

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-hud-prewarm").start()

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
                process.stdin.write(f"{line}\n")
                process.stdin.flush()
                return True
            except (OSError, ValueError, AttributeError):
                # AttributeError: an overlay spawned per recording has no
                # stdin to write to. It is not a resident one and cannot be
                # commanded; the caller falls back to another route.
                # It died between the check and the write. Drop it and let
                # the second attempt start a fresh one.
                log(f"[HUD] resident overlay went away on attempt {attempt}")
                self._discard_resident()
        return False

    def _resident_process(self):
        """The live overlay process, started if it is not running."""
        if self._process and self._process.poll() is None:
            return self._process
        self._discard_resident()

        env = self._overlay_env("")
        env["WHISPER_FLOW_HUD_RESIDENT"] = "1"
        try:
            # Inside the guard, not before it. Making the log file is as able
            # to fail as starting the process is - a full disk fails here
            # first - and this runs on the recording path, where an exception
            # escaping is not a missing overlay but a wedged daemon.
            fd, self._log_path = tempfile.mkstemp(
                suffix=".log", prefix="whisper-flow-hud-")
            os.close(fd)
            self._log_file = open(self._log_path, "a")
            flags = (CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
                     if IS_WINDOWS else 0)
            self._process = subprocess.Popen(
                self._overlay_command(),
                stdin=subprocess.PIPE,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                creationflags=flags,
            )
        except Exception as e:
            log(f"[HUD] could not start the resident overlay: {e}")
            self._process = None
            self._cleanup_files()
        return self._process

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
        with self._lock:
            process = self._process
            self._process = None
            if not process:
                return
            try:
                if process.stdin:
                    process.stdin.close()
            except Exception:
                pass
            try:
                process.wait(timeout=3)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            self._cleanup_files()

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
        end the instant it starts because of a stale one."""
        if not level_file:
            return
        try:
            os.unlink(level_file + STOP_SUFFIX)
        except OSError:
            pass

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
            if RESIDENT and self._process and self._process.poll() is None:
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
            try:
                os.unlink(self._log_path)
            except OSError:
                pass
            self._log_path = None
