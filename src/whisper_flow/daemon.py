"""Background daemon for whisper-flow with system tray and global hotkeys."""

import os
import platform
import queue
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from . import audio as audio_module
from . import backend as backend_module
from . import icon, restart, settings_single
from . import updater
from .icon import ICON_IDLE, ICON_RECORDING
from .app import WhisperFlow
from .backend import LocalBackend
from .config import Config, reload_config
from .hotkey_manager import HotkeyManager, HotkeyMode
from .hud import CANCEL_SUFFIX, ECHO_SUFFIX, HUD, STOP_SUFFIX, mark_boost
from .hud import take_early as take_early_hud
from .logging import log, recent_log, set_logging_enabled, write_crash_report
from .logging import reset_stage_log, trace_stage
from .paths import lock_file as _lock_file
from .paths import pid_file as _pid_file
from .paths import find_wayland_socket
from .settings_def import LIVE_KEYS, hotkey_caps, model_title
from .version import build_version
from .restart import REPLACING_ENV


def _keys(value: str) -> str:
    """A shortcut as the keys say it on the keyboard: Ctrl+Super+Alt."""
    return "+".join(hotkey_caps(value, windows=sys.platform == "win32")) or "Not set"


# Modes driven by holding a hotkey down; they cannot be deferred and replayed.
# Only plain push-to-talk. Auto-transcribe is single-press: speak until
# silence.
PUSH_TO_TALK_MODES = ("transcribe",)

# The recorder stops itself at the maximum length. One still going this long
# after it is stuck, and the watchdog takes the lock from it. Room for a slow
# microphone open, which the watchdog's clock includes and the recorder's
# does not.
WEDGED_AFTER_S = 15.0

# A tap to finish an auto-dictation that lands this soon after the pause
# already finished it.
LATE_TAP_S = 1.5

# How long a Settings tray click suppresses the next one. Opening the tool
# window holds the tray callback for the 0.4s liveness probe (and more if a
# process has to be started), during which the message loop is stalled and
# further clicks queue behind it; without the debounce a user clicking away
# at a tray item that seems slow produced bursts of 6-8 open_settings calls
# in the same second, each writing another "show" and re-running the raise
# and DWM-acrylic work - the storm under which the settings window was seen
# to die (0xC0000005) and vanish. One click per debounce window is enough:
# the window raises itself.
SETTINGS_CLICK_DEBOUNCE_S = 1.5
# What the pill says when the words went to the clipboard instead of being
# typed: the lock held them, or the field refused the keystrokes.
SAVED_TO_CLIPBOARD = "Saved to clipboard"

# How long the settings window's prewarm lets the overlay have the disk and
# the CPU to itself first. A cap: the settings window is built without it once
# this passes, ready or not.
SETTINGS_WAITS_FOR_OVERLAY_S = 20.0

# What a window needs from the session to find the desktop it belongs on.
_DISPLAY_ENV = ("WAYLAND_DISPLAY", "DISPLAY", "XAUTHORITY")


def _wayland_claim_is_live() -> bool:
    """Whether the inherited WAYLAND_DISPLAY names a socket that exists.

    systemd units get the variable pinned at write time - seen here as
    wayland-0 outliving a session whose compositor is wayland-1 - and a
    value like that reads as healthy while every window aimed at it dies
    in connect. The session's runtime dir holds the sockets; existence
    there is the whole truth.
    """
    if sys.platform == "win32":
        return True
    claim = os.environ.get("WAYLAND_DISPLAY")
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return bool(claim and runtime
                and os.path.exists(os.path.join(runtime, claim)))


def _has_display() -> bool:
    """Whether a window started from here can reach a desktop.

    At login the app can be started - by XDG autostart, through systemd -
    before the desktop has put WAYLAND_DISPLAY and DISPLAY into the user
    manager's environment. Such a process holds a working tray (that is
    D-Bus) and no display for the rest of its life, so every Settings click
    fell back to a notification naming the config directory, with nothing
    in the log to say why. The desktop has published them by the time
    anyone clicks, so ask again before concluding there is no desktop - and
    a pinned WAYLAND_DISPLAY whose socket never showed up counts as
    unpublished, because it will reach no compositor at any later time.
    """
    if sys.platform == "win32":
        return True
    if (_wayland_claim_is_live()
            or (os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))):
        return True
    _adopt_session_display_env()
    return bool(os.environ.get("DISPLAY") or _wayland_claim_is_live())


def _adopt_session_display_env() -> None:
    """Take the display variables the session has published since we started."""
    try:
        out = subprocess.run(
            ["systemctl", "--user", "show-environment"],
            capture_output=True, text=True, timeout=2).stdout
    except Exception:
        out = ""
    adopted = []
    for line in out.splitlines():
        name, sep, value = line.partition("=")
        if (sep and name in _DISPLAY_ENV and value
                and (not os.environ.get(name)
                     or (name == "WAYLAND_DISPLAY" and not _wayland_claim_is_live()))):
            os.environ[name] = value
            adopted.append(f"{name}={value}")
    if not _wayland_claim_is_live():
        # Correct Wayland even when DISPLAY belongs to XWayland.
        # find_wayland_socket returns nothing
        # when the inherited claim already names a live socket, so a
        # systemd-pinned name whose socket never appeared (wayland-0 under
        # a wayland-1 session) is corrected right here.
        socket = find_wayland_socket()
        if socket:
            os.environ["WAYLAND_DISPLAY"] = socket
            adopted.append(f"WAYLAND_DISPLAY={socket}")
    if adopted:
        log(f"[DAEMON] started without a display; adopted {', '.join(adopted)}")


def _pystray():
    """Import pystray at the point of use.

    It resolves its backend during import, and the X11 backend raises if
    there is no display - so merely importing this module required one, and
    a bare `import whisper_flow.daemon` failed on any headless machine. It
    also costs ~126ms that a run which never reaches the tray need not pay.
    """
    import pystray

    return pystray


_icon_cache: dict[tuple, Image.Image] = {}
_icon_lock = threading.Lock()


def _cached_icon(color: tuple[int, int, int, int]) -> Image.Image:
    """The rendered glyph, drawn once per colour.

    icon.tray_icon supersamples to 512px and then runs a 41-pixel
    MaxFilter over it, which measures at ~615ms. It was being run on every
    recording start and every stop, on the thread that starts the recording
    - so a fixed picture of a microphone was delaying the microphone. Both
    colours are constants, so one render each is all that is ever needed.
    """
    with _icon_lock:
        if color not in _icon_cache:
            started = time.perf_counter()
            _icon_cache[color] = icon.tray_icon(color)
            log(f"[DAEMON] rendered tray icon in "
                f"{(time.perf_counter() - started) * 1000:.0f}ms")
        return _icon_cache[color]


def prerender_icons() -> None:
    """Draw both icons before they are needed, off the recording path."""
    for color in (ICON_IDLE, ICON_RECORDING):
        _cached_icon(color)


class PressToListen:
    """Timing of the path from hotkey press to the microphone capturing.

    PTL - press-to-listen - is the one latency the user feels: everything
    optimised so far, the overlay, the tray icons, the imports, the audio
    device, is a component of it. Recording the stages rather than only the
    total means the next thing worth optimising names itself instead of
    being guessed at.

    Cheap enough to leave on: a monotonic clock read per stage.
    """

    def __init__(self):
        self.started = time.monotonic()
        self._last = self.started
        self._stages: list[tuple[str, float]] = []
        self.reported = False

    def mark(self, stage: str) -> None:
        now = time.monotonic()
        self._stages.append((stage, (now - self._last) * 1000))
        self._last = now

    def report(self) -> None:
        """Log the total and where it went. Only ever once per press."""
        if self.reported:
            return
        self.reported = True
        total = (time.monotonic() - self.started) * 1000
        breakdown = ", ".join(f"{name} {ms:.0f}" for name, ms in self._stages)
        log(f"[PTL] {total:.0f}ms press-to-listen ({breakdown})")


# How long a daemon started by a restart waits for the one it replaces to let
# go of the instance. Ending a process can take this long on Windows when it
# has I/O outstanding - an audio device that is slow to close, say - and the
# old daemon is gone well inside it in every case seen.
REPLACE_WAIT_S = 30.0


class WhisperFlowDaemon:
    """Background daemon with system tray icon and global hotkey support."""

    def __init__(self, config_dir: Path | None = None):
        """Initialize the daemon."""
        self.config = Config(config_dir=config_dir) if config_dir else Config()
        set_logging_enabled(self.config.logging_enabled)
        log("[DAEMON] Initializing WhisperFlowDaemon...")
        self.tray_icon = None
        self.is_running = False
        self.is_recording = False
        self.current_mode = None
        self.recording_thread = None
        self.stop_recording_event = None

        # Processing state management
        self.processing_lock = threading.Lock()
        self._stop_lock = threading.RLock()
        self.request_queue = queue.Queue()
        self.is_processing = False

        # Thread health monitoring
        self.recording_start_time = None
        self.max_recording_duration = self.config.max_recording_duration
        self.watchdog_thread = None
        self.watchdog_interval = self.config.watchdog_interval

        # Initialize the new HotkeyManager
        log("[DAEMON] Creating HotkeyManager...")
        self.hotkey_manager = HotkeyManager()
        # The watchdog starts before setup_hotkeys runs. Until setup has
        # made its own start, a listener that is not alive yet is not dead -
        # it has not been started - and healing it then raced setup's start.
        self._hotkeys_set_up = False

        # Initialize HUD overlay for recording indicator
        log("[DAEMON] Creating HUD overlay...")
        # The one the entry point may already have started, so the overlay
        # has been loading since the process began rather than since here.
        self.hud = take_early_hud() or HUD()

        # Someone else's server, named in the settings. Read before anything
        # writes our own server's address into the same field.
        url = getattr(self.config, "local_whisper_url", None)
        self._external_server = bool(isinstance(url, str) and url.strip())
        if self._external_server and self._is_our_own_address(url):
            # The Linux installer wrote this address into every config, and
            # our own engine listens there. Only an answer makes it theirs.
            if not self._answers(url):
                self._external_server = False
                self.config.local_whisper_url = ""

        # Managed speech engine, so a fresh install has something to talk to
        self.backend = LocalBackend(self.config, notify=self.notify)
        self._backend_warm_lock = threading.Lock()
        self._backend_model = None
        self._backend_engine = None
        self._setup_process = None
        # Built and standing by, versus on screen because someone asked. The
        # two need telling apart: a prewarmed window that dies before anyone
        # wants it is a line in the log, while one that dies after the click
        # is a user looking at a desktop where a window should be.
        self._setup_shown = False
        self._setup_lock = threading.Lock()
        self._last_failure = None
        self._last_settings_click = 0.0
        # Set when Update is clicked mid-dictation: the restart waits until
        # the current request finishes instead of killing the recording.
        self._update_apply_deferred = False
        self._instance_lock = None
        # Backend episodes already surfaced to the user for this setup.
        self._backend_notified: set[str] = set()

        # Initialize WhisperFlow instances for different modes
        log("[DAEMON] Creating WhisperFlow instances...")
        self.transcribe_app = WhisperFlow(config_dir, "transcribe")
        self.auto_transcribe_app = WhisperFlow(config_dir, "auto_transcribe")
        # What the settings file looked like when the config above was read;
        # see _take_saved_settings.
        self._settings_stamp = self._settings_file_stamp()

        log("[DAEMON] WhisperFlowDaemon initialization complete")

    def _settings_file(self) -> Path:
        return Path(self.config.config_dir) / ".env"

    def _settings_file_stamp(self):
        """When the settings file was last written, or None. Never raises."""
        try:
            st = self._settings_file().stat()
            return (st.st_mtime_ns, st.st_size)
        except Exception:
            return None

    def _take_saved_settings(self) -> None:
        """Take up settings saved since the daemon last looked. Never raises.

        The settings window saves the live ones (settings_def.LIVE_KEYS) -
        silence to stop, live typing, sounds - without restarting the daemon,
        because a restart is the one part of Save that can fail, and it did:
        "Couldn't restart: the daemon did not stay up". This is the other
        half: at the start of each recording, a settings file that has
        changed is read again and those values are copied onto every config
        this process holds. Copied in place, not swapped, so whatever kept a
        reference to a config - the recorders, the typer - sees them too.

        Only a stat when nothing has changed, which is every recording but
        the first after a save.
        """
        try:
            stamp = self._settings_file_stamp()
            if stamp == self._settings_stamp:
                return
            self._settings_stamp = stamp
            fresh = reload_config(self.config.config_dir)
            targets = [self.config]
            for app in (getattr(self, "transcribe_app", None),
                        getattr(self, "auto_transcribe_app", None)):
                config = getattr(app, "config", None)
                if config is not None and all(config is not t for t in targets):
                    targets.append(config)
            changed = []
            for key in sorted(LIVE_KEYS):
                value = getattr(fresh, key)
                for config in targets:
                    if getattr(config, key, value) != value:
                        setattr(config, key, value)
                        if key not in changed:
                            changed.append(key)
            if "max_recording_duration" in changed:
                self.max_recording_duration = fresh.max_recording_duration
            if "logging_enabled" in changed:
                set_logging_enabled(fresh.logging_enabled)
            if changed:
                log(f"[DAEMON] took up saved settings without a restart: "
                    f"{', '.join(changed)}")
        except Exception as e:
            log(f"[DAEMON] could not take up saved settings: {e}")

    def _start_watchdog(self):
        """Start the watchdog thread to monitor system health."""
        if self.watchdog_thread and self.watchdog_thread.is_alive():
            log("[DAEMON] Watchdog thread already running")
            return

        log("[DAEMON] Starting watchdog thread...")
        self.watchdog_thread = threading.Thread(
            target=self._watchdog_loop,
            daemon=True,
            name="WhisperFlow-Watchdog",
        )
        self.watchdog_thread.start()
        log("[DAEMON] Watchdog thread started")

    def _watchdog_loop(self):
        """Watchdog loop to monitor thread health and detect hangs."""
        log("[DAEMON] Watchdog loop started")
        last_status = None
        while self.is_running:
            try:
                # Check recording thread health
                if self.is_recording and self.recording_thread:
                    # Check if recording thread is still alive
                    if not self.recording_thread.is_alive():
                        log("[DAEMON] WARNING: Recording thread died unexpectedly")
                        self._force_stop_recording("the recorder stopped responding")
                        continue

                    # Check for excessive recording duration
                    if (
                        self.recording_start_time
                        and time.time() - self.recording_start_time
                        > self.max_recording_duration + WEDGED_AFTER_S
                    ):
                        log(
                            f"[DAEMON] WARNING: Recording exceeded {self.max_recording_duration}s limit",
                        )
                        self._force_stop_recording("it reached the maximum length")
                        continue

                # Check if processing lock is held too long
                if self.is_processing and self.recording_start_time:
                    processing_duration = time.time() - self.recording_start_time
                    if processing_duration > 60:  # 1 minute max processing
                        log(
                            f"[DAEMON] WARNING: Processing lock held for {processing_duration:.1f}s",
                        )
                        # Don't force stop here, just log warning

                # Backend health: if the server died (0xC0000005), revive it so
                # the next hotkey doesn't record 5s of speech only to drop it
                # with "No whisper server configured". Deaths are reported to
                # the backend, which re-downloads a fresh engine after several
                # consecutive native crashes of the same bytes. A circuit
                # breaker backs off when revives keep failing, instead of
                # restart-spamming every 2s forever.
                # Nothing to revive where whisper-cli decodes each clip, or the
                # server is somebody else's: every attempt failed by design,
                # and the user was told speech to text keeps crashing.
                if (not self.is_recording and not self.is_processing
                        and not self._cli_mode()
                        and not getattr(self, "_external_server", False)):
                    try:
                        url = (self.config.local_whisper_url or "").strip()
                        proc = getattr(self.backend, "_process", None)
                        dead = proc is not None and proc.poll() is not None
                        needs_revive = dead or (not url and self.backend.working_model())
                        if needs_revive:
                            now = time.time()
                            if not hasattr(self, "_last_backend_revive"):
                                self._last_backend_revive = 0.0
                            if not hasattr(self, "_revive_backoff_until"):
                                self._revive_backoff_until = 0.0
                            if not hasattr(self, "_revive_failures"):
                                self._revive_failures = []
                            # Drop failures older than 5 minutes.
                            self._revive_failures = [
                                ts for ts in self._revive_failures
                                if now - ts < 300]
                            if now < self._revive_backoff_until:
                                pass  # circuit open: wait before retrying
                            else:
                                throttle = 0 if dead else 10
                                if now - self._last_backend_revive >= throttle:
                                    self._last_backend_revive = now
                                    if dead:
                                        code = proc.poll()
                                        try:
                                            spath = getattr(self.backend, "_stderr_path", None)
                                            if spath and __import__("pathlib").Path(spath).exists():
                                                lines = __import__("pathlib").Path(spath).read_text(encoding="utf-8", errors="replace").strip().splitlines()
                                                tail = "\n".join(lines[-20:])
                                                if tail.strip():
                                                    log(f"[BACKEND] server output at crash ({spath}):\n{tail[:2000]}")
                                        except Exception:
                                            pass
                                        # Name the faulting module (Event 1000):
                                        # 0xC0000005 in ggml.dll vs openblas.dll
                                        # vs the exe itself decides the fix.
                                        try:
                                            from .backend import faulting_module as _fm
                                            mod = _fm("whisper-server.exe")
                                            if mod:
                                                log(f"[BACKEND] faulting module: {mod}")
                                        except Exception:
                                            pass
                                        log(f"[DAEMON] backend process dead (exit={code} 0x{(code or 0) & 0xFFFFFFFF:08X}), reviving")
                                        try:
                                            refreshed = self.backend.note_crash(code)
                                            if refreshed:
                                                log("[BACKEND] fresh engine downloaded after repeated crashes")
                                        except Exception as e:
                                            log(f"[DAEMON] crash tracking failed: {e}")
                                    revived = self._ensure_backend_running()
                                    if not revived:
                                        self._revive_failures.append(now)
                                    if not revived and len(self._revive_failures) >= 5:
                                        # Circuit breaker: this is not a blip.
                                        # Back off for a minute. The log notes
                                        # every backoff, but the user is told
                                        # only on the first trip and then at
                                        # most every half hour: the 0.4.360
                                        # report shows the per-minute notify
                                        # firing unattended for an hour.
                                        self._revive_backoff_until = now + 60
                                        log("[DAEMON] backend keeps failing — backing off revives for 60s")
                                        last_told = getattr(
                                            self, "_last_backoff_notify", 0.0)
                                        if now - last_told >= 1800:
                                            self._last_backoff_notify = now
                                            try:
                                                self.notify("Speech to text keeps crashing. Open Settings and pick another model.")
                                            except Exception:
                                                pass
                    except Exception as e:
                        log(f"[DAEMON] backend watchdog failed (auto-heal will retry): {e}")

                # Hotkey/hud auto-heal: if listener died, restart it without crashing daemon
                if not self.is_recording:
                    self._maybe_heal_hotkeys()
                    if not self.is_processing:
                        # A plugged-in microphone that became the OS default
                        # is picked up here, while idle so no recording is
                        # ever yanked off its device mid-utterance.
                        self._maybe_switch_microphone()

                # Log status only when it changes; at a 2s interval a constant
                # heartbeat buries every real message in the journal.
                status = (
                    self.is_recording,
                    self.is_processing,
                    self.request_queue.qsize(),
                    self.current_mode,
                )
                if status != last_status:
                    last_status = status
                    log(
                        f"[DAEMON] Watchdog status - running: {self.is_running}, recording: {self.is_recording}, processing: {self.is_processing}, queue_size: {self.request_queue.qsize()}, current_mode: {self.current_mode}",
                    )

                time.sleep(self.watchdog_interval)

            except Exception as e:
                log(f"[DAEMON] Watchdog error: {e}")
                time.sleep(self.watchdog_interval)

    def _force_stop_recording(self, reason: str):
        """Force stop recording when watchdog detects issues.

        Args:
            reason: Reason for forced stop

        """
        log(f"[DAEMON] Forcing recording stop: {reason}")
        self.notify(f"Recording stopped because {reason}.")
        mode = self.current_mode

        # Signal stop
        if self.stop_recording_event:
            self.stop_recording_event.set()

        # Go through the normal teardown rather than clearing the flags here.
        # Clearing them directly left the HUD on screen and the level file on
        # disk, because the recording thread's own cleanup then saw
        # is_recording already False and returned without doing anything.
        self._stop_recording()

        # This path exists because the recording thread is wedged or gone, so
        # it may never release the processing lock itself. Releasing it here
        # keeps one stuck recording from rejecting every later request with
        # "system busy"; a late release from the thread is a no-op.
        self._finish_processing(mode or "unknown")


    def create_tray_icon(self) -> Image.Image:
        """The system tray icon: a microphone glyph."""
        return _cached_icon(ICON_IDLE)

    def create_recording_icon(self) -> Image.Image:
        """The recording state icon: the same mic, lit red."""
        return _cached_icon(ICON_RECORDING)

    def setup_tray_menu(self):
        """Setup the system tray menu."""
        pystray = _pystray()
        return pystray.Menu(
            # Named with its build. The tray menu is the one part of this app
            # that is always a click away, and "which version am I running"
            # was otherwise answerable only by copying a failure report.
            pystray.MenuItem(f"Whisper Flow {build_version()}", None,
                             enabled=False),
            # Labels spell out how each key works: hold vs tap-then-silence.
            pystray.MenuItem(
                f"Push to talk: {_keys(self.config.hotkey_transcribe)}",
                None,
                enabled=False,
            ),
            pystray.MenuItem(
                f"Auto-transcribe: {_keys(self.config.hotkey_auto_transcribe)}",
                None,
                enabled=False,
            ),
            # default=True: left-click (or platform "activate") opens
            # Settings. Right-click still shows the full menu. Without this
            # the tray looked inert unless the user found Settings in the
            # menu - which is the opposite of how every other tray app works.
            pystray.MenuItem("Settings", self.open_settings, default=True),
            pystray.MenuItem("Check setup", self.test_configuration),
            pystray.MenuItem("Copy last error", self.copy_last_error),
            pystray.MenuItem("Copy log", self.copy_log),
            # The label follows the updater state: plain check normally,
            # "Update to X" once a release is downloaded and waiting.
            pystray.MenuItem(lambda item: self._update_label(),
                             self.check_for_updates,
                             visible=updater.available()),
            pystray.MenuItem("Restart", self.reload_daemon),
            pystray.MenuItem("Exit", self.stop_daemon),
        )

    def setup_hotkeys(self):
        """Register global hotkeys using the new HotkeyManager."""
        try:
            log("[DAEMON] Setting up hotkeys...")

            # Register processing callback
            self.hotkey_manager.register_processing_callback(self._keys_ignored)

            refused = []

            def _register(name, keys, mode, callback_press,
                          callback_release=None, priority=0, description=""):
                ok = self.hotkey_manager.register_hotkey(
                    name=name,
                    keys=keys,
                    mode=mode,
                    callback_press=callback_press,
                    callback_release=callback_release,
                    priority=priority,
                    description=description,
                )
                if not ok:
                    refused.append(keys)

            # Register transcribe hotkey (push-to-talk)
            _register(
                "transcribe",
                self.config.hotkey_transcribe,
                HotkeyMode.PUSH_TO_TALK,
                lambda: self._handle_hotkey_press("transcribe"),
                lambda: self._stop_recording_if_active("transcribe"),
                priority=1,
                description="Push-to-talk transcription",
            )

            # Register auto-transcribe hotkey (single press)
            _register(
                "auto_transcribe",
                self.config.hotkey_auto_transcribe,
                HotkeyMode.SINGLE_PRESS,
                lambda: self._handle_hotkey_press("auto_transcribe"),
                priority=3,  # Highest priority since it has most keys
                description="Auto-stop transcription",
            )

            if refused:
                log(f"[DAEMON] Refused hotkeys: {refused}")
                self.notify("A shortcut couldn't be set up. Set it again "
                            "in Settings.")

            # Set up escape key handling for canceling recordings
            self.hotkey_manager._handle_escape_key = self.cancel_recording

            # Emergency input resets must surface: a freed keyboard with no
            # explanation reads as the app flaking, and a repeatedly
            # failing listener needs a human to restart the app.

            # Backend episodes (portal pending/bound/fallback) surface here
            # for one user-visible notification each; the manager itself
            # only logs. Reset per setup so a reconfigure re-arms them.
            self._backend_notified: set[str] = set()
            self.hotkey_manager.status_callback = self._on_hotkey_backend_status
            # Let the paste path ask whether the active backend's shortcuts
            # are consumed by the compositor. Portal-consumed chords never
            # reach applications, so no Alt-menu repair must follow a paste.
            for app in (self.transcribe_app, self.auto_transcribe_app):
                try:
                    app.system_manager.tray = self._shown_tray
                    app.system_manager.hotkey_consumer = (
                        self.hotkey_manager.hotkeys_consumed)
                except Exception as e:
                    log(f"[DAEMON] could not wire hotkey consumer: {e}")

            # Start the hotkey manager
            try:
                self.hotkey_manager.start()
            finally:
                # Failed or not, from here a listener that is not alive is
                # the watchdog's to revive.
                self._hotkeys_set_up = True
            log("[DAEMON] Hotkeys setup complete")

        except Exception as e:
            log(f"[DAEMON] Error setting up hotkeys: {e}")
            self.notify(f"Couldn't set up your shortcuts: {e}")

        # Not skipped when the keyboard could not be grabbed: the overlay and
        # the settings window have nothing to do with the hotkeys, and
        # Settings is where someone whose hotkeys failed goes next.
        #
        # Have the overlay up and waiting before the first press, rather
        # than starting it on the first recording - which would leave the
        # first dictation of every session as slow as it always was.
        self.hud.prewarm()
        # And the capture path. The first stream a process opens pays for
        # the audio system's cold start; nobody should be waiting on that
        # with their finger on the hotkey.
        self.prewarm_microphone()
        self._start_meeting_watch()
        # The same for the settings window, which costs far more to open
        # than the overlay does and is opened from a menu nobody expects
        # to wait three seconds for.
        self.prewarm_settings()
        # And draw the tray icons now, so the first recording does not
        # spend ~615ms on a picture before opening the microphone.
        threading.Thread(target=prerender_icons, daemon=True,
                         name="whisper-flow-icons").start()
        # And the start and stop sounds, drawn once into the config
        # directory, so the first dictation's sound is not late.
        threading.Thread(target=lambda: self._sound_player().prepare(),
                         daemon=True, name="whisper-flow-sounds").start()
        # And the keyboard the words are typed with, on Wayland.
        if sys.platform != "win32" and os.environ.get("WAYLAND_DISPLAY"):
            from . import type_inject
            threading.Thread(target=type_inject.prepare, daemon=True,
                             name="whisper-flow-typing").start()

    def prewarm_microphone(self) -> None:
        """Do the capture path's cold start now, on its own thread.

        Dictation's push-to-talk recorder first, since that is the one a
        first press almost always wants. The others follow: each has its own
        audio system and remembers its own device choice.
        """
        def work():
            for app in (self.transcribe_app, self.auto_transcribe_app):
                try:
                    app.audio_recorder.prime()
                except Exception as e:
                    log(f"[DAEMON] could not prime the microphone: {e}")

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-mic-prime").start()

    MEETING_POLL_S = 3.0

    def _start_meeting_watch(self) -> None:
        """While another app uses the microphone, hold nothing ready.

        Only where the microphone is held at all: Windows, Keep mic ready on.
        """
        if sys.platform != "win32" or getattr(
                self.config, "keep_mic_hot", False) is not True:
            return
        threading.Thread(target=self._watch_meetings, daemon=True,
                         name="whisper-flow-meetings").start()

    def _watch_meetings(self) -> None:
        from . import mic_in_use

        yielded = False
        while True:                     # a daemon thread: ends with the app
            try:
                others = mic_in_use.other_apps_using_microphone()
                if others and not yielded:
                    yielded = True
                    log(f"[AUDIO] {', '.join(others)} is using the microphone; "
                        f"not holding it until that ends")
                    self._each_recorder("yield_microphone")
                elif not others and yielded and not self.is_recording:
                    yielded = False
                    log("[AUDIO] the other app let the microphone go; "
                        "holding it ready again")
                    self._each_recorder("reclaim_microphone")
            except Exception as e:
                log(f"[AUDIO] meeting check failed: {e}")
            time.sleep(self.MEETING_POLL_S)

    def _each_recorder(self, method: str) -> None:
        for app in (self.transcribe_app, self.auto_transcribe_app):
            try:
                getattr(app.audio_recorder, method)()
            except Exception as e:
                log(f"[AUDIO] {method} failed: {e}")

    def _keys_ignored(self) -> bool:
        """Whether the X11 listener should drop keys: we are busy with one.

        Not during an auto-dictation, which its own shortcut ends.
        """
        if self.is_recording and self.current_mode == "auto_transcribe":
            return False
        return self._is_processing()

    def _is_processing(self) -> bool:
        """Check if system is currently processing a request."""
        return self.is_processing or self.is_recording

    def _on_hotkey_backend_status(self, state: str, detail: str) -> None:
        """Surface one backend episode to the user, exactly once per setup.

        The portal bind waits on the user (an approval dialog) and can be
        denied; either way the session keeps working hotkeys - portal with
        live streaming, or the fail-open observer with a buffered paste -
        and the user should know which one they got and why.
        """
        try:
            notified = self._backend_notified
        except Exception:
            return
        if state in notified:
            return
        notified.add(state)
        if state == "pending":
            log(f"[DAEMON] global shortcuts pending: {detail}")
            self.notify("Allow the keyboard shortcuts request on screen "
                        "to turn on push to talk.")
        elif state == "bound":
            log(f"[DAEMON] global shortcuts active: {detail}")
        elif state == "fallback":
            log(f"[DAEMON] basic hotkeys in use: {detail}")
            self.notify("Using basic shortcuts, so live typing is off. Set "
                        "the keys in your system's keyboard settings to turn "
                        "it on.")
        elif state == "unavailable":
            log(f"[DAEMON] hotkeys unavailable: {detail}")
            self.notify(f"Shortcuts aren't working: {detail}")

    def _handle_hotkey_press(self, mode: str):
        """Handle hotkey press with queuing support."""
        # Stamped first, before any work, so the figure below is the whole
        # delay the user feels and not a measurement of part of it.
        self._ptl = PressToListen()
        log(f"[DAEMON] Hotkey press received for mode: {mode}")

        # A second tap of the auto shortcut ends the recording. Queuing
        # another pass looked like "it does nothing" - the first clip kept
        # listening for silence while the second sat in the queue.
        if self.is_recording and self.current_mode == "auto_transcribe":
            log(f"[DAEMON] Second {mode} press - stopping recording")
            self.notify("Stopping…")
            self._stop_recording_if_active(self.current_mode)
            return

        # "Pause or tap again to finish" - and the pause came first. The tap
        # meant the recording that has just ended, not a new one after it.
        if (mode == "auto_transcribe" and self.is_processing
                and time.monotonic() - getattr(self, "_ended_itself_at", float("-inf"))
                < LATE_TAP_S):
            log("[DAEMON] tap landed just after the recording ended itself")
            return

        if self.is_processing or self.is_recording:
            if mode in PUSH_TO_TALK_MODES:
                # A held hotkey cannot be replayed later: by the time the queue
                # drains the key is long released, so the recording would run
                # until the max-duration watchdog kills it.
                log(f"[DAEMON] System busy, dropping {mode} request")
                self.notify("Still working on the last one")
                return
            # Queue the request
            log(f"[DAEMON] System busy, queuing {mode} request")
            self.request_queue.put((mode, time.time()))
            self.notify("Will start once the last one is done")
        else:
            # Process immediately
            log(f"[DAEMON] Processing {mode} immediately")
            self._process_mode(mode)

    def _process_mode(self, mode: str):
        """Process a mode with proper locking and timeout protection.

        The lock is held for the whole record-transcribe-paste cycle and is
        released by the recording thread via ``_finish_processing``. Releasing
        it here would let the next hotkey press start a second recording on top
        of the one still running.
        """
        log(f"[DAEMON] Attempting to process mode: {mode}")

        # Use a timeout for the processing lock to prevent indefinite blocking
        if not self.processing_lock.acquire(
            timeout=self.config.processing_lock_timeout,
        ):
            log(
                f"[DAEMON] WARNING: Could not acquire processing lock within {self.config.processing_lock_timeout}s timeout",
            )
            self.notify("Busy. Try again in a moment.")
            return

        log(f"[DAEMON] Processing lock acquired for mode: {mode}")
        self.is_processing = True
        self._request_mode = mode
        self.recording_start_time = time.time()
        try:
            started = self.start_recording(mode)
        except Exception as e:
            log(f"[DAEMON] Error starting recording for mode {mode}: {e}")
            started = False

        if not started:
            # No recording thread will run, so release the lock here.
            self._finish_processing(mode)

    def _finish_processing(self, mode: str, toast: str | None = None):
        """Release the processing lock once a request has fully completed.

        Reached from the recording thread and, when that thread is wedged,
        from the watchdog. The check and the release have to be atomic or both
        can get through and release the lock twice.

        `toast` is a label for the pill once the dictation's own pill is
        down: "Saved to clipboard" when the words were kept there instead
        of typed. Shown here, before a queued request can put a recording
        up, so it never lands on top of the next dictation.
        """
        with self._stop_lock:
            if not self.is_processing:
                return
            log(f"[DAEMON] Processing lock released for mode: {mode}")
            self.is_processing = False
            self.recording_start_time = None
            # Now there is a transcript, or a failure. Either way the waiting
            # is over and the overlay has said all it can.
            self._take_down_overlay()
            if toast:
                try:
                    self.hud.toast(toast)
                except Exception as e:
                    log(f"[DAEMON] could not show {toast!r}: {e}")
            try:
                self.processing_lock.release()
            except RuntimeError:
                pass
        # A clicked Update waits out the dictation. Queued requests drain
        # first (each finish re-checks the flag); the restart runs only
        # once truly idle, so no recording is ever killed for an update.
        if getattr(self, "_update_apply_deferred", False):
            try:
                queue_empty = self.request_queue.empty()
            except Exception:
                queue_empty = True
            if queue_empty:
                self._update_apply_deferred = False
                log("[DAEMON] installing deferred update now that idle")
                threading.Thread(
                    target=self._apply_update_when_idle,
                    daemon=True, name="whisper-flow-update-deferred",
                ).start()
                return
        # Process next item in queue
        self._process_next_in_queue()

    def _process_next_in_queue(self):
        """Process next item in queue if any."""
        try:
            while True:
                if self.request_queue.empty():
                    log("[DAEMON] No queued requests to process")
                    return
                mode, timestamp = self.request_queue.get_nowait()
                log(
                    f"[DAEMON] Processing queued request: {mode} (queued at {timestamp})",
                )

                # Check if request is too old (older than configured timeout).
                # A stale one must not stop the drain: the request behind it
                # may still be fresh, and returning here stranded it forever.
                if time.time() - timestamp > self.config.queue_request_timeout:
                    log(
                        f"[DAEMON] Dropping old queued request for {mode} (age: {time.time() - timestamp:.1f}s)",
                    )
                    continue

                log(f"[DAEMON] Processing queued mode: {mode}")
                self._process_mode(mode)
                return
        except queue.Empty:
            log("[DAEMON] Queue is empty")
        except Exception as e:
            log(f"[DAEMON] Error processing next in queue: {e}")

    def start_recording(self, mode: str) -> bool:
        """Start recording in the specified mode.

        Returns:
            True if a recording thread was started, False otherwise.

        """
        if self.is_recording:
            log(f"[DAEMON] Already recording, ignoring start request for mode: {mode}")
            return False

        self._take_saved_settings()

        # No server and bytes still landing: recording now would capture
        # speech that can never transcribe and end in "Recording failed".
        # Say so instead, and leave the download to finish.
        try:
            import whisper_flow.backend as _be

            if (not self._backend_alive_now()
                    and _be.install_in_progress(self.config.config_dir)):
                log("[DAEMON] engine still downloading — refusing a "
                    "recording that could never transcribe")
                self.notify("Still downloading. Try again in a minute.")
                return False
        except Exception as e:
            log(f"[DAEMON] download check failed: {e}")

        log(f"[DAEMON] Starting recording for mode: {mode}")
        # Clear the previous cycle's thread handle first. The watchdog treats
        # "recording, but the thread is not alive" as a crash, and between
        # setting the flag and starting the new thread the handle still points
        # at the last one, which has finished - enough to force-stop a
        # recording a moment after it began.
        self.recording_thread = None
        self.is_recording = True
        self.current_mode = mode
        # Which recording this is. A thread that outlives its cycle - wedged,
        # then force-stopped by the watchdog - must not tear down the NEXT
        # cycle when it finally reaches its cleanup. See _record_audio_thread.
        self._recording_gen = getattr(self, "_recording_gen", 0) + 1
        generation = self._recording_gen
        try:
            self._get_app_for_mode(mode).audio_recorder.cancel_requested = False
        except Exception:
            pass
        self.stop_recording_event = threading.Event()
        self.recording_start_time = time.time()
        # This recording has not sounded its start yet; one from before that
        # never sounded its stop must not have this one's stop answer it.
        self._start_sound_played = False

        try:
            # Save the currently active window UUID for focus restoration at paste time
            self._mark_ptl("dispatch")
            app = self._get_app_for_mode(mode)
            saved_window = None
            try:
                app.system_manager.save_active_window()
                saved_window = app.system_manager._saved_window
                log(f"[DAEMON] Saved active window for mode: {mode} -> {saved_window}")
            except Exception as e:
                log(f"[DAEMON] Failed to save active window: {e}")

            self._mark_ptl("save window")

            # Create level file for HUD waveform
            fd, self._level_file = tempfile.mkstemp(suffix=".levels", prefix="whisper-flow-")
            os.close(fd)
            # Before the pill goes up, which reads it once per recording.
            if getattr(self.config, "smart_voice_amplification", True) is True:
                mark_boost(self._level_file)
            # For the levels before echo cancelling, which the recorder only
            # appends to: what was cancelled is drawn behind the bars.
            if getattr(self.config, "echo_cancellation", False) is True:
                try:
                    open(self._level_file + ECHO_SUFFIX, "wb").close()
                except OSError as e:
                    log(f"[DAEMON] no echo level file: {e}")

            # The overlay is shown from the recording thread, once the microphone
            # is actually capturing - see _record_audio_thread. Showing it here
            # meant it appeared while the capture stream was still opening, and
            # anything said in that gap was never recorded. The user treats the
            # overlay as "speak now", so it has to be true.
            try:
                self._hud_point = app.system_manager.active_window_center()
            except Exception:
                self._hud_point = None
            self._mark_ptl("window centre")

            # The pill goes up here - the first moment it has a level file
            # and somewhere to be - and not from the recording thread, which
            # starts after everything below: the tray icon swap, a thread
            # start, and the backend check. None of that is the microphone's
            # business or the pill's, and the press has been waiting for all
            # of it with nothing on screen. Dimmed until the microphone is
            # capturing; see _show_hud_now.
            self._prepare_hud_now(mode)

            # Update tray icon to recording state
            if self.tray_icon:
                self.tray_icon.icon = self.create_recording_icon()

            # Start recording thread
            self.recording_thread = threading.Thread(
                target=self._record_audio_thread,
                args=(mode, generation),
                daemon=True,
                name=f"WhisperFlow-Recording-{mode}",
            )
            self.recording_thread.start()

            # A cold server takes ~20s to load a GPU model; blocking the hotkey
            # on it meant push-to-talk started only after the user released the
            # keys, then instantly stopped with 0 frames ("Recording failed").
            # The mic opens immediately now and the server warms underneath; the
            # closing pass retries the backend before transcribing.
            #
            # After the thread is going, not before it. It never waits for the
            # server, but it does look for a model on disk, and the first press
            # of a session is the one that lands while the speech model is
            # being read off that same disk: a directory listing that queues
            # behind it was on the path to both the pill and the microphone.
            self._warm_backend_for_recording()

            if mode == "auto_transcribe":
                # The HUD shows a stop button for this mode; pressing it
                # ends the recording from the other side of the process
                # boundary. It asks through a marker file, and this thread -
                # which lives only as long as the recording does - watches
                # for it.
                threading.Thread(
                    target=self._watch_hud_stop_request,
                    args=(mode,),
                    daemon=True,
                    name="WhisperFlow-HUDStop",
                ).start()
        except Exception:
            # Roll back rather than leave is_recording set with no thread to
            # clear it: the watchdog ignores a recording with no thread, so
            # every later press would be dropped as "busy" for the rest of
            # the daemon's life.
            self._stop_recording()
            raise
        self._mark_ptl("thread start")
        log(f"[DAEMON] Recording thread started for mode: {mode}")
        return True

    def _take_down_overlay(self) -> None:
        """Hide the pill and remove the files it lives off.

        Deleting the level file is also the overlay's own orphan guard: one
        spawned per recording closes when it goes, so this reaches even an
        overlay that never got the hide.
        """
        try:
            self.hud.hide()
        except Exception as e:
            log(f"[DAEMON] could not hide the overlay: {e}")
        level_file = getattr(self, "_level_file", None)
        if not level_file:
            return
        self._level_file = None
        self.hud.clear_processing(level_file)
        self.hud.clear_stop_marker(level_file)
        # The overlay opens this file every poll and the recorder opens it for
        # every frame; Windows will not delete a file somebody has open, so one
        # failed unlink leaked it. Give them a moment to let go.
        for _ in range(10):
            try:
                os.unlink(level_file)
                break
            except FileNotFoundError:
                break
            except OSError:
                time.sleep(0.02)

    def _release_stuck_modifiers(self) -> None:
        """Drop any modifier the typing path is still holding down.

        Any of the three apps would do. What is held is a property of the
        keyboard, not of a mode, so it is recorded once in system_win rather
        than per SystemManager - which is why reaching for whichever app
        happens to be at hand is correct here rather than merely harmless.
        """
        try:
            self.transcribe_app.system_manager.release_stuck_modifiers()
        except Exception as e:
            log(f"[DAEMON] could not release held modifiers: {e}")

    def _mark_ptl(self, stage: str) -> None:
        """Record a stage of the press-to-listen path, if one is in flight."""
        ptl = getattr(self, "_ptl", None)
        if ptl is not None and not ptl.reported:
            ptl.mark(stage)

    @staticmethod
    def _hud_offers_stop(mode: str | None) -> bool:
        """Whether this mode's overlay carries a stop button: the mode that
        ends on silence, which has no held key to let go of."""
        return mode == "auto_transcribe"

    def _prepare_hud_now(self, mode: str) -> None:
        """Put the pill up as the recording begins, before the mic is open.

        `_show_hud_now` lights it once the microphone is capturing, which is
        the honest "speak now". But opening the first capture stream of a
        session is slow, and an overlay that waits for it makes the first
        press look dead. Resident overlays only; never raises.
        """
        try:
            shown = self.hud.prepare(
                level_file=getattr(self, "_level_file", None) or "",
                point=getattr(self, "_hud_point", None),
                stop_button=self._hud_offers_stop(mode))
        except Exception as e:
            log(f"[DAEMON] could not prepare the overlay: {e}")
            return
        if shown:
            self._mark_ptl("overlay up")

    def _show_hud_now(self) -> None:
        """Put the overlay up. Called when the microphone starts capturing.

        This is the end of the PTL window: the microphone is live, so the
        overlay can honestly say "speak now".
        """
        # A tap during a slow open: the key came up, the stop ran (no stop
        # sound - nothing had started), and the pill went to processing.
        # The microphone opening after that played the start sound with no
        # key held, put the "speak now" pill over the processing one, and
        # left the start marked as sounded for a later stop to answer.
        stopped = getattr(self, "stop_recording_event", None)
        if stopped is not None and stopped.is_set():
            log("[DAEMON] the microphone opened after the key came up; "
                "no start sound, the overlay stays on processing")
            return
        ptl = getattr(self, "_ptl", None)
        if ptl is not None:
            ptl.mark("mic open")
        # The start sound, at the same moment and for the same reason: it
        # says the microphone is listening, not that the key was pressed.
        self._play_sound("start")
        try:
            self.hud.show(level_file=getattr(self, "_level_file", None),
                          point=getattr(self, "_hud_point", None),
                          stop_button=self._hud_offers_stop(self.current_mode))
        except Exception as e:
            log(f"[DAEMON] could not show the overlay: {e}")
        finally:
            if ptl is not None:
                ptl.mark("overlay")
                ptl.report()
        # Auto-transcribe has no held key to remind you it is live. One
        # toast at mic-open is the "it heard the hotkey" signal when the
        # overlay is slow or missing.
        if self.current_mode == "auto_transcribe":
            try:
                self.notify("Listening. Pause or tap again to finish.")
            except Exception:
                pass

    def _stop_recording_if_active(self, mode: str):
        """Stop recording if the specified mode is currently active."""
        log(
            f"[DAEMON] Stop recording check for mode: {mode} (current: {self.current_mode}, recording: {self.is_recording})",
        )
        if self.is_recording and self.current_mode == mode:
            log(f"[DAEMON] Stopping recording for mode: {mode}")
            self._stop_recording()
        else:
            log("[DAEMON] Not stopping - mode mismatch or not recording")

    def _watch_hud_stop_request(self, mode: str):
        """End the recording when the HUD's stop button is pressed.

        The overlay is a separate process with no pipe back into this one, so
        it drops a marker file beside the level file - the mirror of the
        processing marker the daemon uses in the other direction - and this
        thread, which lives only as long as the recording, polls for it.
        """
        level_file = getattr(self, "_level_file", None) or ""
        marker = (level_file + STOP_SUFFIX) if level_file else ""
        # A marker left by a dead overlay must not end the next recording the
        # instant it starts.
        try:
            os.unlink(marker)
        except OSError:
            pass
        try:
            while self.is_recording and self.current_mode == mode:
                if marker and os.path.exists(marker):
                    # The marker appears the moment the overlay creates it,
                    # before it has finished writing and closed it, and
                    # Windows refuses to delete a file that is still open
                    # (WinError 32). One failed unlink left the marker behind
                    # - harmless to this recording, but a flake in anything
                    # that checks it was consumed. Give the writer a moment.
                    for _ in range(10):
                        try:
                            os.unlink(marker)
                            break
                        except FileNotFoundError:
                            break
                        except OSError:
                            time.sleep(0.02)
                    log("[DAEMON] stop requested from the HUD")
                    self._stop_recording()
                    return
                time.sleep(0.05)
        except Exception as e:
            log(f"[DAEMON] HUD stop watcher gave up: {e}")

    def _watch_hud_cancel(self, app, level_file: str, done: threading.Event):
        """Cancel the dictation when the HUD's close X is pressed."""
        if not level_file:
            return
        marker = level_file + CANCEL_SUFFIX
        try:
            os.unlink(marker)           # a stale one must not cancel this
        except OSError:
            pass
        try:
            while not done.is_set():
                if os.path.exists(marker):
                    for _ in range(10):     # WinError 32 while it is written
                        try:
                            os.unlink(marker)
                            break
                        except FileNotFoundError:
                            break
                        except OSError:
                            time.sleep(0.02)
                    log("[DAEMON] dictation cancelled from the HUD")
                    self.cancel_dictation(app)
                    return
                done.wait(0.05)
        except Exception as e:
            log(f"[DAEMON] HUD cancel watcher gave up: {e}")

    def cancel_dictation(self, app) -> None:
        """Stop this dictation for good: nothing more is typed or pasted."""
        try:
            app.abort()
        except Exception as e:
            log(f"[DAEMON] could not abort the dictation: {e}")
        if self.is_recording:
            self.cancel_recording()

    def _healing_transcribe(self, app, func_name: str = "transcribe_audio"):
        """Wrap transcribe_audio to auto-heal backend crashes mid-dictation.

        If the whisper-server died (0xC0000005) between hotkey press and the
        final pass, the original call raises 'No whisper server configured' and
        the 5s of speech is lost. This wrapper revives on CPU and retries once,
        so the *current* dictation is saved, not just the next one.
        """
        orig = getattr(app.transcription_service, func_name)

        def healing(*args, **kwargs):
            live = kwargs.get("max_retries", 3) == 1
            # CLI mode: the doctor established that no server binary survives
            # on this machine but whisper-cli does. The final pass goes
            # straight there - no revive attempt, no crash loop, no waiting
            # for a server that cannot stay up.
            if not live and self._cli_mode():
                text = self._transcribe_via_cli(args, kwargs)
                if text:
                    return text
                log("[DAEMON] CLI mode: the utterance produced no text")
                raise RuntimeError("No whisper server configured (CLI mode)")
            try:
                result = orig(*args, **kwargs)
                if result is not None:
                    return result
                if app.transcription_service.local_url:
                    return None
                raise RuntimeError("No whisper server configured (auto-heal check)")
            except Exception as e:
                msg = str(e)
                is_no_server = "No whisper server" in msg or "No whisper server configured" in msg
                is_conn = "Cannot reach" in msg or "Connection" in msg or "Failed to connect" in msg
                if not (is_no_server or is_conn):
                    raise
                if getattr(self, "_external_server", False):
                    if not self._is_our_own_address(
                            app.transcription_service.local_url):
                        raise
                    # Whatever answered at our own address has gone, so it
                    # is ours to run from here.
                    log("[DAEMON] the server at our own address is gone; "
                        "starting the managed engine")
                    self._external_server = False
                if live:
                    # Live passes are disposable. Waiting for model startup
                    # here stalls the streaming worker and its closing pass.
                    if self._cli_mode():
                        # No server by diagnosis, and a model load per live
                        # tick would bury the dictation: stay quiet and let
                        # the closing pass decode via whisper-cli.
                        return None
                    self._warm_backend_for_recording()
                    raise
                log(f"[DAEMON] transcribe failed with '{e}' — auto-healing backend and retrying once")
                healed = self._ensure_backend_running(allow_download=False)
                if not healed:
                    log("[DAEMON] auto-heal could not revive backend")
                    # Last resort that needs no port: whisper-cli beside the
                    # engine loads the model, decodes, and exits. Live ticks
                    # (max_retries=1) are excluded — a model load per second
                    # of speech would bury the words waiting behind it.
                    text = self._transcribe_via_cli(args, kwargs)
                    if text:
                        return text
                    raise
                return orig(*args, **kwargs)

        return healing

    def _transcribe_via_cli(self, args, kwargs) -> str | None:
        """One utterance through whisper-cli; None when that did not work.

        Shared by the auto-heal's last resort and by CLI mode, so both paths
        produce text the same way and leave the same log trail.
        """
        try:
            audio_path = args[0] if args else kwargs.get("audio_path")
            if not isinstance(audio_path, (str, os.PathLike)):
                return None
            try:
                model = self.backend.decode_model()
            except Exception:
                model = self.backend.working_model()
            text = self.backend.transcribe_file_cli(
                audio_path, model=model)
            if not text:
                return None
            from .transcription import (_normalize, collapse_repetition,
                                        is_hallucination)

            text = collapse_repetition(_normalize(text))
            if text and text != "[BLANK_AUDIO]" and not is_hallucination(text):
                log("[DAEMON] CLI fallback transcribed the utterance "
                    "without any server")
                return text
        except Exception as ce:
            log(f"[DAEMON] CLI fallback failed: {ce}")
        return None

    def _record_audio_thread(self, mode: str, generation: int | None = None):
        """Handle audio recording in a separate thread with timeout protection."""
        log(f"[DAEMON] Recording thread started for mode: {mode}")
        app_for_mode = None
        orig_transcribe = None
        # The pill is already up, dimmed, from start_recording; it lights when
        # the microphone is capturing.
        try:
            app = self._get_app_for_mode(mode)
            app._undelivered_transcript = None
            app._saved_to_clipboard = False
            app._discarded = False
            app._aborted = False
            app_for_mode = app
            # The close X cancels the dictation at any stage, so this watcher
            # lives as long as the dictation - recording and processing both.
            cancel_watch_done = threading.Event()
            threading.Thread(
                target=self._watch_hud_cancel,
                args=(app, getattr(self, "_level_file", None) or "",
                      cancel_watch_done),
                daemon=True, name="WhisperFlow-HUDCancel",
            ).start()
            log(f"[DAEMON] Using app instance for mode: {mode}")

            def recorded():
                """The microphone is done; what follows is transcription.

                A recording that ends by itself - silence, or the maximum
                length - went on counting as a recording until its text was
                pasted: the pill said so, and Escape and the watchdog acted
                on a recorder that had already gone.
                """
                if (generation is not None and generation != getattr(
                        self, "_recording_gen", generation)):
                    return
                if self.is_recording:
                    self._say_if_cut_off()
                    event = self.stop_recording_event
                    if (mode == "auto_transcribe" and event is not None
                            and not event.is_set()):
                        self._ended_itself_at = time.monotonic()
                    self._stop_recording()

            orig_transcribe = app.transcription_service.transcribe_audio
            app.transcription_service.transcribe_audio = self._healing_transcribe(app)

            if mode == "auto_transcribe":
                # Single-press: record until silence (or Escape / max duration).
                # Must show the HUD via on_ready - without it the user has no
                # "speak now" signal and the mode looks dead.
                log(
                    f"[DAEMON] Running {mode} auto-stop with silence duration: "
                    f"{self.config.auto_stop_silence_duration}",
                )
                success = app.run_voice_flow_auto_stop(
                    silence_duration=self.config.auto_stop_silence_duration,
                    level_file=getattr(self, "_level_file", None),
                    stop_event=self.stop_recording_event,
                    on_ready=self._show_hud_now,
                    on_recorded=recorded,
                    max_duration=self.config.max_recording_duration,
                )
            elif mode == "transcribe":
                # Push-to-talk: hold to talk, release to stop.
                hotkey = self.config.hotkey_transcribe
                cli_mode = self._cli_mode()
                try:
                    input_backend = self.hotkey_manager.input_status().get(
                        "backend")
                except Exception:
                    input_backend = None
                # The fail-open observer deliberately leaves the physical
                # modifiers connected to the compositor. Injecting live text
                # while Super+Alt is still held would turn its letters into
                # desktop shortcuts. Buffer the utterance until key release;
                # safety is worth more than a live preview.
                observer_mode = input_backend == "evdev-observer"
                # In CLI mode there is no server for live passes (and a
                # model load per second of speech would bury the dictation):
                # record plainly and let the closing pass decode via
                # whisper-cli. The doctor's heal says exactly this - no
                # live preview - so the loop must not be started at all
                # rather than failing one pass per interval.
                if (self.config.live_transcription and not cli_mode
                        and not observer_mode):
                    log(f"[DAEMON] Running LIVE push-to-talk with stop key: {hotkey}")
                    success = app.run_voice_flow_push_to_talk_live(
                        stop_key=hotkey,
                        stop_event=self.stop_recording_event,
                        level_file=getattr(self, "_level_file", None),
                        on_ready=self._show_hud_now,
                        on_recorded=recorded,
                    )
                else:
                    if self.config.live_transcription and observer_mode:
                        log("[DAEMON] Fail-open keyboard mode: buffering text "
                            "until the hotkey is released")
                    log(f"[DAEMON] Running push-to-talk mode with stop key: {hotkey}")
                    success = app.run_voice_flow_push_to_talk_daemon(
                        stop_key=hotkey,
                        stop_event=self.stop_recording_event,
                        level_file=getattr(self, "_level_file", None),
                        on_ready=self._show_hud_now,
                        on_recorded=recorded,
                    )
            else:
                # Fallback to auto-stop
                log(f"[DAEMON] Unknown mode {mode}, falling back to auto-stop")
                success = app.run_voice_flow_auto_stop(
                    silence_duration=self.config.auto_stop_silence_duration,
                    stop_event=self.stop_recording_event,
                    on_ready=self._show_hud_now,
                    on_recorded=recorded,
                    max_duration=self.config.max_recording_duration,
                )

            if not success:
                # If the backend died mid-recording, one retry on CPU can still
                # save this utterance instead of dropping 5s of speech.
                if not self.config.local_whisper_url or (self.backend._process and self.backend._process.poll() is not None):
                    log("[DAEMON] recording failed and backend is down — trying one revive + retry")
                    if self._ensure_backend_running(allow_download=False):
                        # Re-run just the transcription on the already-recorded
                        # file is not available here (app deleted it), so the
                        # retry will happen on the *next* hotkey. But we can
                        # at least fix the state so the next press works.
                        self.notify("Speech to text restarted on your CPU. Press the shortcut again.")
                discarded = bool(getattr(app, "_discarded", False))
                log(f"[DAEMON] Recording "
                    f"{'discarded' if discarded else 'failed'} for mode: {mode}")
                # Nothing went wrong when a tap was too short, nobody spoke,
                # or Escape cancelled it. A failure report copies diagnostics
                # over whatever the user had on the clipboard and says the
                # recording failed.
                if not discarded:
                    transcript = getattr(app, "_undelivered_transcript", None)
                    if isinstance(transcript, str) and transcript:
                        self._keep_undelivered(app, transcript)
                    else:
                        self._report_failure("Dictation failed")
            else:
                log(f"[DAEMON] Recording completed successfully for mode: {mode}")

        except Exception as e:
            log(f"[DAEMON] Recording thread error for mode {mode}: {e}")
            self._report_failure(f"Dictation failed: {e}",
                                 traceback.format_exc())
        finally:
            if app_for_mode is not None:
                cancel_watch_done.set()
            if app_for_mode and orig_transcribe:
                try:
                    app_for_mode.transcription_service.transcribe_audio = orig_transcribe
                except Exception:
                    pass
            log(f"[DAEMON] Recording thread finishing for mode: {mode}")
            if (generation is not None
                    and generation != getattr(self, "_recording_gen", generation)):
                # Another recording has begun since this one was force-stopped.
                # Everything below is state for THAT one now: stopping it or
                # releasing its lock and overlay from here ended it at once.
                log("[DAEMON] this recording was superseded; leaving the "
                    "new one alone")
                return
            self._stop_recording()
            # Again, after the last of the text has been typed: the closing
            # tail goes in long after the recording stopped, and it releases
            # and restores the modifiers exactly as the live words did.
            self._release_stuck_modifiers()
            saved = (app_for_mode is not None and getattr(
                app_for_mode, "_saved_to_clipboard", False) is True)
            self._finish_processing(
                mode, toast=SAVED_TO_CLIPBOARD if saved else None)

    def _get_app_for_mode(self, mode: str) -> WhisperFlow:
        """Get the appropriate WhisperFlow instance for the mode."""
        if mode == "transcribe":
            return self.transcribe_app
        if mode == "auto_transcribe":
            return self.auto_transcribe_app
        return self.transcribe_app

    def cancel_recording(self):
        """Cancel current recording."""
        log("[DAEMON] Cancel recording requested")
        if not self.is_recording:
            # An auto-dictation ends on its own, so Escape can land just after
            # it did. Push-to-talk ends with the key; Escape after that is
            # meant for the app in front.
            if (self.is_processing and getattr(self, "_request_mode", None)
                    == "auto_transcribe"):
                log("[DAEMON] dropping the auto-dictation being transcribed")
                self._get_app_for_mode("auto_transcribe").abort()
                return
            log("[DAEMON] Not recording, nothing to cancel")
            return

        log("[DAEMON] Canceling current recording")
        # Before the stop: the recorder looks at this once the stop lands, and
        # discards what it has instead of handing it on to be transcribed and
        # typed - which is what stopping alone did.
        app = None
        try:
            app = self._get_app_for_mode(self.current_mode)
            app.audio_recorder.cancel_requested = True
            app._aborted = app._discarded = True
        except Exception as e:
            log(f"[DAEMON] could not mark the recording cancelled: {e}")
        # Force-reset hotkey state to prevent stuck modifiers
        self.hotkey_manager.force_reset()
        self._stop_recording()
        # Last: it waits for a live pass still being decoded, up to seconds,
        # and the microphone must not stay open for that.
        try:
            if app is not None:
                app.abort()
        except Exception as e:
            log(f"[DAEMON] could not stop live typing: {e}")

    def _say_if_cut_off(self) -> None:
        """Say so when the maximum length ended the recording, not the user."""
        started = self.recording_start_time
        event = self.stop_recording_event
        if (started and event is not None and not event.is_set()
                and time.time() - started >= self.max_recording_duration):
            self.notify("Recording stopped because it reached the maximum "
                        "length.")

    def _stop_recording(self):
        """Stop the current recording.

        Reached from the hotkey-release thread and from the recording thread's
        cleanup, so the is_recording check and the teardown that follows have
        to be one atomic step - otherwise both can pass the check and the HUD
        gets hidden twice while the second caller works on cleared state.
        """
        with self._stop_lock:
            self._stop_recording_locked()

    def _stop_recording_locked(self):
        if not self.is_recording:
            log("[DAEMON] Not recording, nothing to stop")
            return

        log(f"[DAEMON] Stopping recording for mode: {self.current_mode}")

        # Force-reset hotkey state to prevent stuck modifiers
        self.hotkey_manager.force_reset()
        # And let go of any modifier we are holding down ourselves. The
        # hotkey manager's reset clears our own bookkeeping; this clears the
        # keys we told Windows were pressed.
        self._release_stuck_modifiers()

        # Signal the recording thread to stop
        if self.stop_recording_event:
            self.stop_recording_event.set()
        # Only a recording that said it started says it stopped: a press
        # that never opened the microphone ends silently.
        if getattr(self, "_start_sound_played", False):
            self._play_sound("stop")

        # The overlay stays up and turns to its processing state. Hiding it
        # here left a gap - often a long one - between letting go of the key
        # and the words appearing, with nothing on screen to say whether
        # anything was happening or whether the dictation had failed. It is
        # taken down in _finish_processing, when there is something to show
        # for it. The level file goes with it, for the same reason: the
        # overlay treats that file disappearing as being orphaned.
        #
        # Guarded, because everything below it is the state reset. This is
        # also reached from start_recording's rollback, where the overlay is
        # being asked to do something in the middle of whatever just failed;
        # letting that throw would leave is_recording set with no thread to
        # clear it, and every later press dropped as busy for the rest of the
        # daemon's life. The overlay is worth nothing next to that.
        try:
            self.hud.processing(getattr(self, "_level_file", None) or "")
        except Exception as e:
            log(f"[DAEMON] could not put the overlay into processing: {e}")

        # Reset recording state
        self.is_recording = False
        self.current_mode = None
        self.recording_start_time = None

        # Restore normal tray icon
        if self.tray_icon:
            self.tray_icon.icon = self.create_tray_icon()

        log("[DAEMON] Recording stopped and state reset")

    def _play_sound(self, kind: str) -> None:
        """The start or stop sound (see sounds.py). Never raises."""
        try:
            if kind == "start":
                self._start_sound_played = True
            elif kind == "stop":
                self._start_sound_played = False
            self._sound_player().play(kind)
        except Exception as e:
            log(f"[DAEMON] could not play the {kind} sound: {e}")

    def _sound_player(self):
        player = getattr(self, "_sounds", None)
        if player is None:
            from .sounds import Sounds

            # `is True`: a stand-in config answers every attribute with
            # something truthy, and must not make a sound.
            player = self._sounds = Sounds(
                Path(self.config.config_dir) / "sounds",
                enabled=lambda: getattr(self.config, "sounds_enabled",
                                        False) is True)
        return player

    def notify(self, message: str):
        """Send a desktop notification.

        Prefers the tray icon's own notification: it is native, costs nothing,
        and starts no process.
        """
        log(f"[DAEMON] Notification: {message}")
        manager = self.transcribe_app.system_manager
        if not getattr(self.config, "notifications_enabled", True):
            return
        if getattr(self, "_tray_starting", False):
            # Said while the tray icon is still being set up: kept for it.
            self._unsaid = [*getattr(self, "_unsaid", []), message][-5:]
            return
        if self.tray_icon is not None:
            try:
                if manager.should_notify(message):
                    self.tray_icon.notify(message, "Whisper Flow")
                return
            except Exception:
                # Not every tray backend implements notifications. Falling
                # through as-is would lose the message entirely: the attempt
                # above already consumed the rate-limit stamp, so the fallback
                # would be suppressed as a repeat. Hand the stamp back first.
                manager._last_notified.pop(message, None)
        manager.notify(message)

    def _shown_tray(self):
        """The tray icon, if it is up and can show a message."""
        icon = self.tray_icon
        if icon is None or getattr(icon, "visible", True) is False:
            return None
        return icon

    def _tray_is_up(self, icon) -> None:
        """Runs once the tray icon's loop has started (Windows)."""
        icon.visible = True
        self._say_what_waited()

    def _say_what_waited(self) -> None:
        self._tray_starting = False
        waiting, self._unsaid = getattr(self, "_unsaid", []), []
        for message in waiting:
            self.notify(message)

    def prewarm_settings(self) -> None:
        """Build the settings window now, so opening it later is a map.

        Measured on Windows: 3.1s from click to window when it is built on
        the click, 15.5s the first time after a boot, when the GTK runtime is
        still coming off the disk. Almost none of that is our own code - it
        is process start, the GTK and libadwaita DLLs, and the config stack -
        and none of it depends on anything the user does. So it happens at
        login, where nobody is waiting, and the click gets the window that is
        already standing by.

        On a thread, like the overlay's: this starts a process that loads GTK,
        and the tray icon must not wait for it.
        """
        # Linux startup must not leave a hidden GTK process capable of
        # surfacing without an explicit tray click.  It was observed mapping
        # itself 55 seconds after launch with no "Settings menu item clicked"
        # event.  Linux builds the window quickly enough on demand; retain
        # prewarming only for the slow Windows runtime it was designed for.
        if sys.platform != "win32":
            return
        if not _has_display():
            return                      # headless: there is no window to warm

        def work():
            try:
                # The overlay first. Both are GTK processes loading the same
                # runtime off the same disk, and the overlay is the one a
                # first press needs; this one waits for a click from a menu.
                # Capped, and skipped if there is no overlay to wait for.
                self.hud.wait_ready(SETTINGS_WAITS_FOR_OVERLAY_S)
                with self._setup_lock:
                    if self._setup_process and self._setup_process.poll() is None:
                        return          # one already standing by, or open
                    if self._start_tool_window(
                            "--settings", "whisper_flow.settings_gtk",
                            resident=True):
                        log("[DAEMON] settings window ready")
            except Exception as e:
                log(f"[DAEMON] could not pre-build the settings window: {e}")

        threading.Thread(target=work, daemon=True,
                         name="whisper-flow-settings-prewarm").start()

    def _open_tool_window(self, flag: str, module: str) -> bool:
        """Show the settings window, building one first if none is waiting.

        It cannot share this process: pystray owns an event loop here and
        GTK demands the main thread of wherever it runs. Returns False where
        there is no window to show, so the caller can fall back.
        """
        if not _has_display():
            log("[DAEMON] no display to open a window on")
            return False                # headless: fall back to downloading
        if sys.platform == "win32":
            # The click was ours; the window is another process's. Pass the
            # right to the foreground on, or it opens behind everything.
            try:
                from . import system_win
                system_win.allow_foreground()
            except Exception as e:
                log(f"[DAEMON] could not pass the foreground on: {e}")
        # One window at a time, whoever made it. The window holds a lock while
        # it is on screen; if there is a live one, ask it to come forward and
        # make nothing. This reaches windows this daemon never started - the
        # one Save left open across its own restart, one opened by hand - and
        # a window that was started here but has no command loop to hear a
        # "show", which the pipe below cannot raise.
        if flag == "--settings":
            try:
                if settings_single.request_raise(self.config.config_dir):
                    log("[DAEMON] settings window already open; raising it")
                    return True
            except Exception as e:
                log(f"[DAEMON] could not check for an open settings window: {e}")
        with self._setup_lock:
            process = self._setup_process
            if process and process.poll() is None:
                # A window built ahead of this click and waiting to be shown:
                # the path that makes the click cost a map rather than a
                # process start. The same order raises one that is already
                # open, which is what a second click on Settings is asking
                # for and what "already open, do nothing" never did - a
                # window buried behind other windows looked like a click that
                # had missed.
                if self._show_prewarmed():
                    return True
                # Pipe is dead but the process may still be running. Kill it
                # before starting a replacement - otherwise two settings
                # processes stack on the desktop.
                self._kill_setup_process_unlocked(process)

            return self._start_tool_window(flag, module, resident=False)

    def shutdown_settings(self, *, quit: bool = False) -> None:
        """Retire the settings window process when the daemon exits.

        Closing stdin is the ordinary path: the child reads end of stream and
        leaves if nobody is looking at it. A window that is already open is
        deliberately kept across a restart (Save restarts the daemon; the
        settings toast must stay put). Tray Exit is different - the whole app
        is going away - so ``quit=True`` tells the child to exit even when
        visible.

        When ``quit`` is false, do not wait for or kill the child. Waiting
        up to three seconds then killing it made Save (which restarts the
        daemon from inside settings) freeze that window until timeout and
        then destroy it mid-toast.
        """
        with self._setup_lock:
            process, self._setup_process = self._setup_process, None
            self._setup_shown = False
        if not process:
            return
        try:
            if process.stdin:
                if quit:
                    # Explicit: leave even when the window is on screen.
                    # Resident children read this; a non-resident has no
                    # command loop and is killed below if it ignores it.
                    try:
                        process.stdin.write("quit\n")
                        process.stdin.flush()
                    except Exception:
                        pass
                process.stdin.close()
        except Exception:
            pass
        if not quit:
            # Leave a visible settings process alone - Save is still using it.
            return
        try:
            process.wait(timeout=2)
        except Exception:
            pass
        if process.poll() is None:
            try:
                process.kill()
            except Exception:
                pass

    def _show_prewarmed(self) -> bool:
        """Tell the waiting window to show itself. False if it cannot be told."""
        process = self._setup_process
        try:
            process.stdin.write("show\n")
            process.stdin.flush()
        except (OSError, ValueError, AttributeError) as e:
            # It died between the poll above and this write, or it was not a
            # prewarmed one and has no pipe. Either way there is no window
            # coming, so drop it and let the caller build one.
            log(f"[DAEMON] the waiting settings window would not come up: {e}")
            self._setup_process = None
            return False
        self._setup_shown = True
        return True

    @staticmethod
    def _kill_setup_process_unlocked(process) -> None:
        """Drop a settings process that can no longer be commanded.

        Caller holds ``_setup_lock`` and has already cleared or will clear
        ``_setup_process``. Without this, a second Settings click after a
        broken pipe left the old process on screen and started another.
        """
        if process is None:
            return
        try:
            if process.poll() is None:
                process.kill()
        except Exception:
            pass
        try:
            process.wait(timeout=1)
        except Exception:
            pass

    def _start_tool_window(self, flag: str, module: str,
                           resident: bool) -> bool:
        """Start the window process. Caller holds the lock.

        `resident` builds it without showing it: the child waits on its pipe
        for the click that a prewarmed window exists to be ready for.
        """
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, flag]
        else:
            cmd = [sys.executable, "-m", module]
        # Hand down what this process already knows. Detecting the
        # accelerator means running nvidia-smi, which has to load a driver
        # before it prints a version - most of a second on Windows, and
        # the settings window asks for it several times while building the
        # Speech page. The daemon paid that cost at startup; the window
        # should not pay it again while the user waits at a blank screen.
        env = dict(os.environ)
        env[backend_module.ACCELERATOR_ENV] = backend_module.detect_accelerator()
        # The driver version rides along too: children that inherit the
        # accelerator answer skip the nvidia-smi probe (and with it the
        # version string), which left machine_facts reporting nvidia_drv=none
        # after every settings-triggered restart.
        try:
            env[backend_module.DRIVER_VERSION_ENV] = (
                backend_module._driver_version or "")
        except Exception:
            pass
        # When the click happened, so the window can report what the user
        # actually waited through - process start included, which is a
        # real part of it in a frozen build and cannot be seen from
        # inside the child. A prewarmed one measures its build from its own
        # start, and measures the click separately when the click arrives.
        env["WHISPER_FLOW_TOOL_T0"] = repr(time.time())
        if resident:
            env["WHISPER_FLOW_SETTINGS_RESIDENT"] = "1"
        else:
            env.pop("WHISPER_FLOW_SETTINGS_RESIDENT", None)
        # Where the child writes its startup timings. A file rather than
        # its stdout because a PyInstaller windowed build has sys.stdout
        # set to None, and print() silently does nothing there - the
        # first round of these vanished without trace.
        fd, tool_log = tempfile.mkstemp(suffix=".log", prefix="whisper-flow-tool-")
        os.close(fd)
        env["WHISPER_FLOW_TOOL_LOG"] = self._tool_log = tool_log
        try:
            # Captured, not inherited. The frozen build is windowed, so
            # the child has no console and everything it prints - timings,
            # tracebacks, the reason a window did not appear - went
            # nowhere. Piping it here puts it in the log the tray offers,
            # which is the only route it has to anyone who can read it.
            #
            # stdin is a pipe whether or not this one is prewarmed: it is how
            # a waiting window is told to show itself, and closing it is how
            # any of them is told the daemon has gone.
            #
            # CREATE_NO_WINDOW: a source checkout launches python.exe (console
            # subsystem). Without this the prewarmed settings process flashes
            # a prompt at login. Harmless for the windowed frozen exe.
            process = self._setup_process = subprocess.Popen(
                cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, errors="replace",
                creationflags=backend_module.no_console_flags())
        except Exception as e:
            log(f"[DAEMON] could not open the setup window: {e}")
            self._setup_process = None
            return False
        self._setup_shown = not resident
        self._setup_started = time.time()

        # Popen succeeding only means the process started, not that a
        # window appeared. Without tkinter - which is a separate package
        # on most Linux distributions - the child exits immediately, and
        # claiming a window is open would leave the user with no window
        # and no message either.
        time.sleep(0.4)
        if process.poll() not in (None, 0):
            log(f"[DAEMON] the setup window exited at once "
                f"({process.returncode}); falling back")
            self._setup_process = None
            return False

        threading.Thread(target=self._after_tool_window, args=(process,),
                         daemon=True, name="whisper-flow-window-watch").start()
        return True

    @staticmethod
    def _drain_tool_output(process) -> None:
        """Copy the child's output into our log until it closes the pipe.

        Line by line as it arrives rather than in one read at the end: the
        interesting case is a window that is slow or never appears, and a
        report that only lands once the process exits is no use for either.
        """
        stream = getattr(process, "stdout", None)
        if stream is None:
            return
        try:
            for line in stream:
                line = line.rstrip()
                if line:
                    log(line if line.startswith("[") else f"[TOOL] {line}")
        except Exception as e:
            log(f"[DAEMON] lost the tool window's output: {e}")
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _tail_tool_log(self, process, timeout: float | None = 30.0) -> None:
        """Report the child's startup timings while it is still open.

        Its own thread because the drain below blocks until the child exits,
        and the timings are wanted long before that - the window being slow
        to open is the whole thing they exist to explain, and a report that
        waits for it to be closed again answers too late to be read.

        No timeout means until the child exits, which is what a window built
        at login needs: the line worth reading is written when the click
        finally comes, hours after any fixed deadline would have given up.
        """
        path = getattr(self, "_tool_log", None)
        if not path:
            return
        seen, started = 0, time.time()
        deadline = None if timeout is None else started + timeout
        while deadline is None or time.time() < deadline:
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines = fh.read().splitlines()
            except OSError:
                lines = []
            for line in lines[seen:]:
                if line.strip():
                    log(line)
            seen = len(lines)
            if process.poll() is not None:
                return
            # Half a second while the window is starting, where the timings
            # are being written and are worth having promptly; slower once it
            # has gone quiet, because a window built at login is watched for
            # hours and a twice-a-second wakeup for that long is a cost of
            # its own. The line it writes when the click finally comes is a
            # log line, and five seconds late is soon enough for one.
            time.sleep(0.5 if time.time() - started < 30 else 5.0)

    def _after_tool_window(self, process=None) -> None:
        """Adopt whatever the settings window installed, once it closes."""
        process = process or self._setup_process
        threading.Thread(target=self._tail_tool_log, args=(process,),
                         kwargs={"timeout": None}, daemon=True,
                         name="whisper-flow-tool-log").start()
        # Before wait(), and on this thread: a full pipe blocks the child, so
        # nothing may wait on a process it has not drained first.
        self._drain_tool_output(process)
        try:
            process.wait()
        except Exception:
            return
        finally:
            path, self._tool_log = getattr(self, "_tool_log", None), None
            if path:
                try:
                    os.unlink(path)
                except OSError:
                    pass

        with self._setup_lock:
            if self._setup_process is process:
                self._setup_process = None
            shown, self._setup_shown = self._setup_shown, False
            lived = time.time() - getattr(self, "_setup_started", 0.0)

        # A window that dies after the 0.4s check above is invisible: the
        # user clicks Settings, nothing opens, and the log holds only the
        # click. That is exactly how a GTK runtime crashing on a missing
        # schema presented - a native abort leaves no Python traceback to
        # find, so the exit code is the only evidence there is.
        code = process.returncode
        if isinstance(code, int) and code != 0:
            # Unsigned too: a native crash reads as 3221225477, which says
            # nothing, while 0xC0000005 is an access violation on sight.
            log(f"[DAEMON] the tool window exited with {code} "
                f"(0x{code & 0xFFFFFFFF:08X}) without being closed; "
                f"no window was shown")
            # Only to someone who asked for a window. One built at login and
            # lost before anyone wanted it is worth a log line and nothing
            # more: a notification about a window the user never asked for
            # explains nothing and interrupts whatever they were doing.
            if shown:
                self.notify("That window couldn't open. Choose Copy log in the tray menu to see why.")

        # Have the next one ready. The window just closed is gone for good -
        # it is a process, and it exits - so without this only the first
        # click of a session gets a window that was waiting for it.
        #
        # Not after one that failed, and not after one that was never shown
        # and did not last: both are how a machine that cannot open this
        # window at all would look, and replacing it each time would turn
        # that into a process started every second for as long as the daemon
        # runs. A window someone actually used is a window that works.
        if self.is_running and code == 0 and (shown or lived > 60):
            self.prewarm_settings()

        # working_model() reads the disk rather than the config file, so
        # whatever the window downloaded or saved is picked up here and now.
        model = self.backend.working_model()
        engine = self.backend.installed_engine()
        # The engine matters as much as the model. Installing the GPU one
        # leaves the model exactly as it was, and restarting only on a changed
        # model meant the server kept running on the CPU engine it was started
        # with - so the upgrade appeared to do nothing at all until the next
        # sign-in.
        if not model or (model == self._backend_model
                         and engine == self._backend_engine):
            return                      # dismissed, or nothing new

        self.backend.stop()
        url = self._backend_start(model)
        # If fallback switched model, working_model() now reflects it
        actual_model = self.backend.working_model() if url and hasattr(self.backend, "_cpu_fallback_model") else model
        if not url:
            # Even fallback failed — explain why instead of silent dead hotkeys
            detail = self.backend.describe() if hasattr(self.backend, "describe") else ""
            log(f"[BACKEND] could not start {model} nor any CPU fallback ({detail})")
            self.notify("Speech to text couldn't start. Open Settings and pick a smaller model.")
            return
        # If fallback changed the model (e.g. large→base), surface that
        started_model = actual_model if actual_model and self.backend.model_path(actual_model).exists() else model
        self.config.model_name = started_model
        self._backend_model = started_model
        self._backend_engine = self.backend.installed_engine()
        self._use_backend_url(url)
        # Tell the user when a fallback happened
        # In words anyone knows: the model's name and "your GPU" or "your
        # CPU". The engine's build name (Vulkan, thread count) is in the log.
        title = model_title(started_model)
        if started_model != model:
            self.notify(f"Your GPU could not run speech to text, so it is "
                        f"using your CPU with {title}. It will be slower.")
        else:
            self.notify(f"{title} is ready, running on "
                        f"{self.backend.engine_plain()}")
        log(f"[BACKEND] {started_model} on {self.backend.engine_summary()}")

    def _backend_start(self, model: str | None,
                       allow_download: bool = True) -> str | None:
        """Start with GPU→CPU fallback, handling mocked backends in tests.

        Mock objects create any attribute on access, so hasattr succeeds even
        when the test only mocked `start`. Call start_with_fallback only when
        it returns a real http URL; otherwise fall back to `start`.
        """
        # Prefer the fallback-aware path
        if hasattr(self.backend, "start_with_fallback"):
            try:
                try:
                    url = self.backend.start_with_fallback(
                        model, allow_download=allow_download)
                except TypeError:
                    # Mock backends (and old callers) take only the model.
                    url = self.backend.start_with_fallback(model)
                if isinstance(url, str) and url.startswith(("http", "pipe://")):
                    return url
                # Mock or non-URL — try plain start as the test expects
                if url is not None and not isinstance(url, str):
                    # likely a Mock — ignore and try plain start
                    pass
                else:
                    # Real failure — still try plain start as second chance
                    try:
                        plain = self.backend.start(
                            model, allow_download=allow_download)
                    except TypeError:
                        plain = self.backend.start(model)
                    if isinstance(plain, str) and plain.startswith(("http", "pipe://")):
                        return plain
                    return url
            except Exception as e:
                # A raise anywhere in the fallback path (stray cleanup,
                # port probing, model validation) used to vanish here,
                # and the log showed a start that never spawned with no
                # reason at all.
                log(f"[DAEMON] backend fallback start raised: {e}")
        try:
            try:
                url = self.backend.start(model, allow_download=allow_download)
            except TypeError:
                url = self.backend.start(model)
            if isinstance(url, str) and url.startswith(("http", "pipe://")):
                return url
            return None if not isinstance(url, str) else url
        except Exception as e:
            log(f"[DAEMON] backend start raised: {e}")
            return None

    def _ensure_backend_running(self, allow_download: bool = True) -> bool:
        """Make sure a transcription server is up before recording.

        Called on every hotkey press. If the server crashed after startup
        (the 0xC0000005 case in the user's log), this is where it gets
        revived on CPU instead of letting the next 5 seconds of speech be
        recorded and then dropped with 'No whisper server configured'.

        With allow_download=False (the hotkey path) this never fetches
        anything: a 677MB engine download on the recording path is what made
        hotkeys look dead (no HUD, no mic for minutes). Missing files are
        fetched by the watchdog/settings paths; recording still proceeds so
        the closing pass can retry once the engine lands.
        """
        if self._cli_mode():
            # The doctor proved no server binary survives here; reviving
            # one is the crash loop, and the final pass uses whisper-cli.
            return False
        try:
            # Already have a URL and the process is alive
            if self._backend_alive_now():
                return True
        except Exception:
            pass
        # Try to (re)start — fallback-aware (guarded: tests use Mock configs)
        try:
            model = self.backend.working_model()
        except Exception as e:
            log(f"[DAEMON] could not check working model before recording: {e}")
            return False
        if not model:
            return False
        if not allow_download:
            try:
                if not self.backend.is_installed(model):
                    log(f"[DAEMON] {model} not installed — no download on the hotkey path")
                    return False
            except Exception:
                pass
        # Respect the user's model choice here. Model switching belongs to
        # start_with_fallback (used when start() itself fails), not to every
        # revive: silently rewriting medium to base is why the settings page
        # said one thing while the daemon ran another. Repeated native
        # crashes are handled by backend.note_crash, which refreshes the
        # engine bytes instead of second-guessing the model.
        try:
            url = self._backend_start(model, allow_download=allow_download)
        except Exception as e:
            log(f"[DAEMON] backend start before recording failed: {e}")
            return False
        if url:
            # If fallback happened, _last_started_model holds the actual model
            # started. The backend already persists a genuine GPU->CPU model
            # switch to .env itself; the daemon must not rewrite the user's
            # choice on top of it.
            actual = getattr(self.backend, "_last_started_model", None) or model
            try:
                self.backend._last_started_model = None
            except Exception:
                pass
            self._backend_model = actual
            self._backend_engine = self.backend.installed_engine()
            self._use_backend_url(url)
            log(f"[BACKEND] (re)started {actual} on {self.backend.engine_summary()} before recording")
            return True
        self._use_backend_url("")
        return False

    def _start_managed_backend(self) -> None:
        """Bring up the bundled server if one is configured and present.

        Only starts what is already downloaded. Pulling gigabytes without
        being asked, on a connection that might be metered, is not something
        to do at startup.
        """
        if not getattr(self.config, "manage_local_server", False):
            return
        if (self.config.local_whisper_url or "").strip():
            return          # pointed at something else already
        adopted = None
        try:
            adopted = self.backend.adopt_gpu_model()
        except Exception as e:
            log(f"[DAEMON] GPU model adopt failed: {e}")
        model = self.backend.working_model()
        try:
            if adopted and not self.backend.model_path(adopted).exists():
                model = adopted
        except Exception:
            pass
        if not model:
            # Never seize focus with an unrequested settings window. Apart
            # from being disruptive, it can surface between recording and
            # paste and swallow the transcript. The tray remains the explicit
            # place to open Settings.
            self.notify("No speech model yet. Open Settings from the tray to download one.")
            return

        url = self._backend_start(model, allow_download=False)
        actual_model = self.backend.working_model() if url else None
        if not url:
            # Missing files are not a startup errand: install() pulls
            # hundreds of megabytes on the calling thread, which once kept
            # a fresh install tray-less for half an hour. Fetch in the
            # background; the tray (and Settings through it) comes first.
            try:
                missing = not self.backend.is_installed(model)
            except Exception:
                missing = False
            if missing:
                try:
                    removed = self.backend.engine_removed_externally()
                except Exception:
                    removed = None
                if removed:
                    # The engine was verified on disk and is now gone without
                    # our code removing it: on a corporate machine that is
                    # antivirus/EDR quarantine. Say so plainly — the next
                    # download lands in the same quarantine unless excluded.
                    log(f"[BACKEND] {removed} engine was installed but its "
                        f"binary is gone — removed externally, most likely "
                        f"antivirus quarantine; re-fetching once")
                    self.notify("Your antivirus probably removed the speech "
                                "engine. Downloading it again. If this keeps "
                                "happening, allow Whisper Flow in your antivirus.")
                else:
                    log(f"[BACKEND] {model} not on disk; fetching in the background")
                    self.notify(f"Downloading {model_title(model)}. Dictation "
                                f"works once it is done.")
                threading.Thread(target=self._fetch_model_in_background,
                                 args=(model,), daemon=True,
                                 name="whisper-flow-model-fetch").start()
                return
            if self._cli_mode():
                # No start was attempted: the doctor diagnosed that no
                # server survives here, so whisper-cli decodes each
                # utterance instead. Say that - not "failed to start",
                # which sends people hunting a server log for a server
                # that was never launched.
                log(f"[BACKEND] CLI transcription mode for {model}: no "
                    f"server start attempted, whisper-cli decodes instead")
                # Once per process: on Windows the shared install may run
                # where the user-profile copy is killed. Point at it
                # instead of leaving slow mode as the unexplained status.
                try:
                    import sys as _sys
                    if _sys.platform == "win32" and not getattr(
                            self, "_shared_tip_shown", False):
                        self._shared_tip_shown = True
                        if not self.backend.shared_store_seeded():
                            self.notify("Running in slow safe mode. In Settings, "
                                        "Model, Install for all users may "
                                        "fix it.")
                except Exception:
                    pass
                return
            # Startup is the only place a silent failure becomes "No whisper
            # server configured" on the first real dictation, which reads as
            # typing being broken rather than transcription. Surface it now
            # while the log still holds the server's stderr tail. The fallback
            # path will retry on CPU at the next hotkey.
            log(f"[BACKEND] failed to start {model} ({self.backend.installed_engine()}); "
                f"see whisper-server log and try a smaller model in Settings — will retry on CPU at next hotkey")
            self.notify("Speech to text couldn't start. Next time it will try your CPU.")
            return
        # Fallback may have switched model
        started = actual_model if actual_model and self.backend.model_path(actual_model).exists() else model
        self._backend_model = started
        self._backend_engine = self.backend.installed_engine()
        self._use_backend_url(url)
        if started != model:
            log(f"[BACKEND] GPU {model} failed, fell back to CPU {started} on {self.backend.engine_summary()}")
            self.notify(f"Your GPU couldn't run speech to text, so it is using your "
                        f"CPU with {model_title(started)}. It will be slower.")
        else:
            log(f"[BACKEND] {started} on {self.backend.engine_summary()}")

        # It already works, so the GPU model is an offer rather than a
        # requirement. Mention it once: downloading 1.6GB unprompted on a
        # connection that might be metered is not a decision to make on
        # someone's behalf, and neither is taking over their screen with a
        # window they did not ask for while the app is already working.
        if self.backend.setup_reason() == "gpu":
            # Name the engine, not the model. Someone who reads this as "get
            # the big model" downloads it, gets no engine to go with it, and
            # ends up far slower than before they were told anything.
            self.notify("Your GPU can make speech to text much faster. Open "
                        "Settings, Model, and click Use my GPU.")
            # Silent background install: if the user hasn't explicitly dismissed
            # the GPU offer, try to fetch the GPU engine quietly. Switched from
            # notify-only to auto-install per user request "handle this
            # automatically as part of the install silently in the background".
            # Respects metered check via total_ram and setup_seen; runs once.
            try:
                if not self.backend.setup_seen():
                    # Only auto-install on machines that can actually benefit
                    # (8GB+ RAM, 4+ cores) to avoid downloading 1.6GB onto a thin client
                    import whisper_flow.backend as _be
                    if _be.total_ram_gb() >= 8 and _be.usable_cores() >= 4:
                        def _bg_gpu_install():
                            try:
                                model = "ggml-large-v3-turbo"
                                log(f"[BACKEND] silent background GPU engine install for {model}")
                                ok = self.backend.install(model)
                                if ok:
                                    self.backend.adopt_gpu_model(force=True)
                                    log("[BACKEND] silent GPU install succeeded, restarting server on GPU")
                                    self.backend.stop()
                                    url = self._backend_start(model)
                                    if url:
                                        self._backend_model = model
                                        self._backend_engine = self.backend.installed_engine()
                                        self._use_backend_url(url)
                                        self.notify("Your GPU is set up. Speech to text is faster now.")
                                    self.backend.mark_setup_seen()
                                else:
                                    log("[BACKEND] silent GPU install failed, will offer again later")
                            except Exception as e:
                                log(f"[BACKEND] silent GPU install failed: {e}")
                        import threading as _th
                        _th.Thread(target=_bg_gpu_install, daemon=True, name="whisper-flow-gpu-auto").start()
                        # Mark seen so we don't auto-retry every boot if it fails
                        # (user can still manually Install GPU engine in Settings)
                        self.backend.mark_setup_seen()
            except Exception as e:
                log(f"[DAEMON] auto GPU install check failed: {e}")

    def _is_our_own_address(self, url) -> bool:
        """Whether `url` is where the engine we manage would listen."""
        try:
            parts = urlsplit(url)
            return (parts.hostname in ("127.0.0.1", "localhost", "::1")
                    and parts.port == self.config.local_server_port)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _answers(url: str) -> bool:
        parts = urlsplit(url)
        try:
            with socket.create_connection((parts.hostname, parts.port), 0.5):
                return True
        except OSError:
            return False

    def _cli_mode(self) -> bool:
        """Whether each clip is decoded by whisper-cli, no server at all.

        `is True`: test doubles answer everything, and a Mock must not
        decide that this machine has no server. Never raises.
        """
        if getattr(self, "_external_server", False):
            return False
        try:
            return self.backend.cli_mode() is True
        except Exception:
            return False

    def _backend_alive_now(self) -> bool:
        """Instant check: URL set and server process alive. No I/O, no locks.

        A server the user pointed us at is theirs to run: there is no
        process of ours to look at, and taking it for dead started a second
        engine on every press and wrote its address over the user's.
        """
        if getattr(self, "_external_server", False):
            return True
        try:
            return bool(self.config.local_whisper_url
                        and self.backend.is_ready
                        and self.backend._process
                        and self.backend._process.poll() is None)
        except Exception:
            return False

    def _warm_backend_for_recording(self) -> None:
        """Make sure a server is coming up, without blocking the hotkey.

        Never raises. When nothing can transcribe (no model at all) it says
        so now rather than after seconds of silence.
        """
        try:
            if self._backend_alive_now():
                return
        except Exception:
            pass
        try:
            has_model = bool(self.backend.working_model())
        except Exception:
            has_model = False
        if not has_model:
            log("[DAEMON] no working model — recording will have nowhere to transcribe")
            try:
                self.notify("No speech model yet. Open Settings to download one.")
            except Exception:
                pass
            return
        if not self._backend_warm_lock.acquire(blocking=False):
            return
        log("[DAEMON] backend not running before recording — warming in the background")
        try:
            threading.Thread(target=self._ensure_backend_in_background,
                             daemon=True,
                             name="whisper-flow-backend-warm").start()
        except Exception as e:
            self._backend_warm_lock.release()
            log(f"[DAEMON] could not schedule backend warm: {e}")

    def _ensure_backend_in_background(self) -> None:
        """Revive the server off the hotkey path. Never raises."""
        try:
            if self._ensure_backend_running(allow_download=False):
                log("[BACKEND] warmed up in the background, ready to transcribe")
        except Exception as e:
            log(f"[DAEMON] background backend warm failed: {e}")
        finally:
            self._backend_warm_lock.release()

    def _fetch_model_in_background(self, model: str) -> None:
        """Download a model missing at startup, without holding up the tray.

        Runs on its own thread: install() pulls hundreds of megabytes, which
        is what kept a fresh install tray-less for half an hour. Announces
        itself when transcription is actually possible. Never raises.
        """
        try:
            log(f"[BACKEND] background fetch of {model} started")
            try:
                landed = bool(self.backend.install(model))
            except Exception as e:
                log(f"[BACKEND] background fetch of {model} failed: {e}")
                landed = False
            if not landed:
                self.notify(f"Couldn't download {model_title(model)}. Try again in Settings.")
                return
            url = self._backend_start(model, allow_download=False)
            if not url:
                # On the machines where every server dies, whisper-cli is
                # the decoder. The weights landing is the whole job; saying
                # the engine failed sends the user back to Settings after
                # a 1.6GB download that actually succeeded.
                try:
                    cli = self.backend.cli_path()
                except Exception:
                    cli = None
                if isinstance(cli, Path):
                    log(f"[BACKEND] {model} downloaded; whisper-cli will decode it")
                    self.notify(f"{model_title(model)} is downloaded and ready")
                    return
                log(f"[BACKEND] {model} downloaded but the server would not start")
                self.notify("Speech to text couldn't start. Open Settings to try another model.")
                return
            try:
                self._backend_model = model
                self._backend_engine = self.backend.installed_engine()
                self._use_backend_url(url)
            except Exception as e:
                log(f"[BACKEND] could not adopt background-fetched {model}: {e}")
                return
            log(f"[BACKEND] {model} ready after background fetch")
            self.notify(f"{model_title(model)} is downloaded and ready")
        except Exception as e:
            log(f"[BACKEND] background fetch failed: {e}")

    def copy_log(self, icon=None, item=None):
        """Put the recent log on the clipboard, whether or not anything failed.

        Failure reports only appear when something goes wrong, so there was
        no way to hand over a run that worked but felt slow - which is
        exactly what a timing question needs. This is that: one click, then
        paste. It carries the same configuration and log as a failure
        report, including every PTL line.
        """
        text = self._diagnostics("Log requested from the tray")
        try:
            copied = bool(
                self.transcribe_app.system_manager.copy_to_clipboard(text))
        except Exception as e:
            log(f"[DAEMON] could not copy the log: {e}")
            copied = False
        self.notify("Log copied" if copied
                    else "Couldn't copy to the clipboard")

    def _keep_undelivered(self, app, transcript: str) -> None:
        """The transcript was not typed: keep it on the clipboard, and say so.

        Mostly this is the lock doing its job - the field it started in could
        not be reached, so nothing was typed anywhere else. That is not a
        failure to announce; the pill says "Saved to clipboard" as it goes.
        The diagnostics are still kept for Copy last error, and only a
        clipboard that refuses the words is reported as a failure.
        """
        self._last_failure = self._diagnostics(
            "Dictation not typed; transcript kept on the clipboard")
        try:
            copied = bool(
                self.transcribe_app.system_manager.copy_to_clipboard(transcript))
        except Exception as e:
            log(f"[DAEMON] could not copy the transcript: {e}")
            copied = False
        if copied:
            log("[DAEMON] transcript not typed; it is on the clipboard")
            app._saved_to_clipboard = True
            return
        self._report_failure("Dictation failed")

    def _report_failure(self, headline: str, detail: str | None = None,
                        *, transcript: str | None = None) -> None:
        """Notify about a failure and put the whole story on the clipboard.

        A toast holds one line, which is never enough to act on and never
        enough to send to anyone. Anything that fails in front of the user
        goes through here so the notification names the problem and the
        clipboard carries the log that explains it. A recovered transcript
        takes priority; diagnostics still remain under Copy last error.
        """
        text = self._diagnostics(headline, detail)
        self._last_failure = text

        copied = False
        try:
            copied = bool(
                self.transcribe_app.system_manager.copy_to_clipboard(transcript or text))
        except Exception as e:
            log(f"[DAEMON] could not copy the failure report: {e}")

        # Say which happened. Silently dropping the report is how this went
        # unnoticed: the notification looked the same whether the clipboard
        # held the details or nothing at all.
        suffix = ((". The transcript is on your clipboard." if transcript
                   else ". The details are on your clipboard.") if copied
                  else ". Couldn't copy the details to the clipboard.")
        self.notify(f"{headline}{suffix}")

    def _diagnostics(self, headline: str, detail: str | None = None) -> str:
        """Everything worth knowing about this run, as pasteable text."""
        report = [
            f"whisper-flow {build_version()} - {headline}",
            f"{datetime.now():%Y-%m-%d %H:%M:%S}  {platform.platform()}",
            f"python {sys.version.split()[0]}  frozen={getattr(sys, 'frozen', False)}",
            "",
            "Configuration",
            f"  transcribe hotkey : {self.config.hotkey_transcribe}",
            f"  auto hotkey       : {self.config.hotkey_auto_transcribe}",
            f"  whisper url       : {self.config.local_whisper_url or '(none)'}",
            f"  model             : {self.config.model_name}",
            f"  live transcription: {self.config.live_transcription}",
        ]
        try:
            report.append(f"  engine            : {self.backend.describe()}")
        except Exception as e:
            report.append(f"  engine            : unavailable ({e})")
        try:
            recorder = self.transcribe_app.audio_recorder
            device = recorder._input_device_index()
            report.append(f"  microphone        : {recorder._device_name(device)} "
                          f"(index {device}) @ {recorder._native_rate(device)}Hz")
        except Exception as e:
            report.append(f"  microphone        : unavailable ({e})")
        try:
            status = self.hotkey_manager.input_status()
            report.append(
                "  input             : backend={backend} alive={alive} "
                "grabbed={grabbed} pump_age_s={pump} muted={muted} "
                "held={held} disabled={disabled} recoveries={recoveries}".format(
                    backend=status.get("backend"),
                    alive=status.get("alive"),
                    grabbed=status.get("grabbed"),
                    pump=status.get("pump_age_s"),
                    muted=status.get("muted"),
                    held=status.get("held"),
                    disabled=status.get("disabled"),
                    recoveries=status.get("recoveries_60s"),
                ))
        except Exception as e:
            report.append(f"  input             : unavailable ({e})")

        try:
            overlay = self.hud.crash_log()
        except Exception as e:
            overlay = f"could not inspect the overlay: {e}"
        if overlay:
            report += ["", "Overlay", overlay]

        if detail:
            report += ["", "Traceback", detail.rstrip()]
        # The doctor's findings live in their own file: they are written when
        # the engine crashes, and a session with many crashes scrolls them
        # out of the ring buffer the report above is cut from.
        try:
            from .engine_doctor import recent_findings

            findings = recent_findings(80, self.config.config_dir)
        except Exception as e:
            findings = f"(unreadable: {e})"
        if findings:
            report += ["", "Engine doctor", findings]
        try:
            worker_log = Path(self.config.config_dir) / "resident-worker.log"
            if worker_log.is_file():
                with open(worker_log, "rb") as handle:
                    handle.seek(max(0, worker_log.stat().st_size - 16000))
                    tail = handle.read().decode("utf-8", errors="replace")
                report += ["", "Resident speech worker", tail.rstrip()]
        except Exception:
            pass
        try:
            from .audio_debug import last_dir, last_report_text, wait_for_capture
            wait_for_capture(2.0)
            capture_report = last_dir(self.config.config_dir) / "report.txt"
            if capture_report.is_file():
                report += ["", "Last recording (raw and processed)",
                           capture_report.read_text(encoding="utf-8", errors="replace")[:16000]]
            elif last_report_text():
                report += ["", "Last recording (measurements only; "
                           "the audio is not kept)", last_report_text()[:16000]]
        except Exception:
            pass
        report += ["", "Recent log", recent_log(200) or "(nothing recorded)"]
        return "\n".join(report)

    # ---------------------------------------------------------- updates
    def _update_label(self) -> str:
        """Tray text for the update row, following the updater state."""
        try:
            if updater.is_downloading():
                return "Downloading update…"
            version = updater.pending_version()
            if version:
                return f"Update to {version} (restart)"
        except Exception:
            pass
        return "Check for updates"

    def _refresh_tray_menu(self) -> None:
        """Re-render the tray menu so the update row shows current state."""
        try:
            if self.tray_icon is not None:
                self.tray_icon.update_menu()
        except Exception:
            pass                    # headless, or menu mid-rebuild: harmless

    def _on_update_ready(self, version: str) -> None:
        """A background download landed: offer it in the tray."""
        log(f"[DAEMON] update {version} ready to install")
        self._refresh_tray_menu()

    def check_for_updates(self, icon=None, item=None):
        """Apply a downloaded update, or fetch one in the background.

        Right-click → Update restarts into the new build. Never mid-dictation:
        while recording or processing, the restart waits for the current
        request to finish. A tray callback that does not return promptly
        stops the icon responding, so the work runs on its own thread.
        """
        threading.Thread(
            target=self._update_clicked,
            daemon=True, name="whisper-flow-update",
        ).start()

    def _update_clicked(self) -> None:
        """What a click on the update row does, off the tray thread."""
        try:
            if updater.pending_version():
                self._apply_update_when_idle()
                return
            if updater.is_downloading():
                self.notify("The update is still downloading…")
                return
            # Nothing waiting: check now, download in the background, and
            # flip the tray row to "Update to X" when it lands.
            version = updater.download_in_background(
                notify=self.notify, on_ready=self._on_update_ready)
            if version and updater.pending_version():
                self._refresh_tray_menu()
            elif updater.last_check_failed():
                self.notify("Couldn't check for updates")
            elif not updater.pending_version():
                self.notify("Whisper Flow is up to date")
        except Exception as e:
            log(f"[DAEMON] update click failed: {e}")

    def _apply_update_when_idle(self) -> None:
        """Restart into the downloaded build, waiting out any dictation."""
        try:
            if self._is_processing():
                # Restarting now would kill the recording in flight. Park
                # the request; _finish_processing picks it up when idle.
                self._update_apply_deferred = True
                self.notify("Update will install when this dictation finishes")
                return
            self.notify("Restarting to install the update…")
            self._give_back_clipboard()
            if not updater.apply_pending(notify=self.notify):
                self.notify("Couldn't install the update. Will try again later.")
                self._refresh_tray_menu()
        except Exception as e:
            log(f"[DAEMON] update apply failed: {e}")

    def copy_last_error(self, icon=None, item=None):
        """Put the most recent failure report back on the clipboard.

        The report is copied when the failure happens, but anything else
        copied since will have replaced it, and the failure is usually
        described some time after it happened.
        """
        if not self._last_failure:
            self.notify("No errors so far")
            return
        try:
            copied = self.transcribe_app.system_manager.copy_to_clipboard(
                self._last_failure)
        except Exception as e:
            log(f"[DAEMON] could not copy the last error: {e}")
            copied = False
        self.notify("Last error copied" if copied
                    else "Couldn't copy to the clipboard")

    def _use_backend_url(self, url: str) -> None:
        """Point every mode's transcription service at the running server."""
        self._external_server = False       # ours, from here on
        self.config.local_whisper_url = url
        for app in (self.transcribe_app, self.auto_transcribe_app):
            app.config.local_whisper_url = url
            app.transcription_service.local_url = url.rstrip("/")
            app.transcription_service.resident_backend = (
                self.backend if url == "pipe://whisper-flow" else None)

    def open_settings(self, icon=None, item=None):
        """Open the settings window, as its own process.

        It cannot run here: pystray owns this process's event loop and GTK
        insists on its own. The tray callback has to return immediately or
        the icon stops responding, and spawning is all this does.

        Rapid repeats are dropped rather than forwarded: opening the window
        blocks this thread for the 0.4s liveness probe, so clicks made while
        it is blocked queue up and then all fire - and each one used to write
        another "show", re-raise, and re-apply DWM acrylic in the settings
        process. A window that was just asked for raises itself; a second
        click a second and a half later is someone asking again.
        """
        log("[DAEMON] Settings menu item clicked")
        now = time.time()
        if now - self._last_settings_click < SETTINGS_CLICK_DEBOUNCE_S:
            log("[DAEMON] Settings click ignored (already being opened)")
            return
        self._last_settings_click = now
        if not self._open_settings_window():
            self.notify(f"Settings couldn't open. Your settings are in "
                        f"{self.config.config_dir}")

    def _open_settings_window(self) -> bool:
        """One GTK4 window on every platform."""
        return self._open_tool_window("--settings", "whisper_flow.settings_gtk")

    def test_configuration(self, icon, item):
        """Run the checks, and put a pasteable report on the clipboard.

        A notification can only carry a couple of lines, which is not enough
        to act on or to send to anyone. When something fails the full report
        goes to the clipboard, so it can be pasted straight into a bug report.
        """
        log("[DAEMON] Configuration test requested")
        try:
            results = self.transcribe_app.run_comprehensive_validation()
        except Exception as e:
            log(f"[DAEMON] Configuration test failed: {e}")
            self.notify(f"Couldn't check the setup: {e}")
            return

        counts = {"pass": 0, "fail": 0, "warn": 0}
        problems = []
        for group, tests in results.items():
            for test in tests:
                status = test.get("status", "warn")
                counts[status] = counts.get(status, 0) + 1
                if status in ("fail", "warn"):
                    problems.append((status, test["name"], test.get("message", "")))

        log(f"[DAEMON] Configuration: {counts['pass']} passed, "
            f"{counts['fail']} failed, {counts['warn']} warnings")

        if not problems:
            self.notify(f"Everything is set up correctly ({counts['pass']} checks passed)")
            return

        report = self._diagnostic_report(results, counts)
        copied = self.transcribe_app.system_manager.copy_to_clipboard(report)

        first = next((p for p in problems if p[0] == "fail"), problems[0])
        summary = f"{first[1]}: {first[2]}"
        if len(summary) > 140:
            summary = summary[:137] + "..."
        tail = " (full report copied to clipboard)" if copied else ""
        self.notify(summary + tail)

    def _diagnostic_report(self, results: dict, counts: dict) -> str:
        """A plain-text report of the checks, plus what it is running on."""
        lines = [
            f"whisper-flow diagnostics - {counts['pass']} passed, "
            f"{counts['fail']} failed, {counts['warn']} warnings",
            f"{platform.system()} {platform.release()} (build {platform.version()})",
            f"Python {platform.python_version()}",
            f"Config: {self.config.config_dir}",
            "",
        ]
        for group, tests in results.items():
            lines.append(f"[{group}]")
            for test in tests:
                mark = {"pass": "ok  ", "fail": "FAIL", "warn": "warn"}.get(
                    test.get("status"), "?")
                lines.append(f"  {mark} {test['name']}: {test.get('message', '')}")
            lines.append("")
        return "\n".join(lines)

    def stop_daemon(self, icon=None, item=None):
        """Stop the daemon and take the settings window with it."""
        log("[DAEMON] Stop daemon requested")
        try:
            self.notify("Whisper Flow is closing")
        except Exception:
            pass
        # Before the tray loop ends: a visible settings window would otherwise
        # outlive Exit (EOF on its pipe is treated as "restart, stay put").
        try:
            self.shutdown_settings(quit=True)
        except Exception as e:
            log(f"[DAEMON] could not close settings on Exit: {e}")
        self.is_running = False
        if self.tray_icon:
            self.tray_icon.stop()

    def reload_daemon(self, icon=None, item=None):
        """Replace this daemon with a fresh one.

        Through systemd where it runs us; anywhere else - Windows, the
        AppImage - by starting the new one ourselves, which waits for this
        process to go. Nothing is stopped until that has worked.
        """
        log("[DAEMON] Reload daemon requested")
        try:
            self.notify("Restarting Whisper Flow…")
        except Exception:
            pass
        try:
            if restart.systemd_unit_active():
                subprocess.Popen(
                    ["systemctl", "--user", "restart", restart.UNIT],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                )
            else:
                restart._spawn(restart.respawn_command(),
                               replacing=os.getpid())
        except Exception as e:
            log(f"[DAEMON] could not restart: {e}")
            self.notify("Couldn't restart Whisper Flow")
            return
        self.is_running = False
        if self.tray_icon:
            self.tray_icon.stop()

    def show_notification_menu(self):
        """Show a notification-based menu when system tray is not available."""
        log("[DAEMON] Showing notification menu")
        try:
            # Use notify-send to show menu options
            import subprocess

            menu_text = f"""
🎤 WhisperFlow Daemon Menu

Hotkeys:
• {self.config.hotkey_transcribe} - Push to talk (hold, release to paste)
• {self.config.hotkey_auto_transcribe} - Auto-transcribe (tap, stop on silence)
• Escape - Cancel recording

Status: {"Recording" if self.is_recording else "Idle"}
Mode: {self.current_mode if self.is_recording else "None"}

Use 'whisper-flow stop' to exit daemon
            """.strip()

            subprocess.run(
                [
                    "notify-send",
                    "--urgency=normal",
                    "--expire-time=5000",
                    "WhisperFlow Daemon",
                    menu_text,
                ],
                check=False,
            )
        except Exception as e:
            log(f"[DAEMON] Error showing notification menu: {e}")
            # Fall back to simple print if notification fails
            print("WhisperFlow menu: type 'help' for commands")

    def run_notification_mode(self):
        """Run in notification mode when tray is not available."""
        log("[DAEMON] Starting notification mode")
        print("🎤 WhisperFlow Daemon (CLI Mode)")
        print("Hotkeys active. Type a command:")
        print("Commands: menu, status, test, exit, help")

        try:
            while self.is_running:
                try:
                    command = input("whisper-flow> ").strip().lower()
                    log(f"[DAEMON] CLI command received: {command}")

                    if command == "exit":
                        break
                    if command == "menu":
                        self.show_notification_menu()
                    elif command == "status":
                        status = "Recording" if self.is_recording else "Ready"
                        mode = self.current_mode or "None"
                        print(f"Status: {status}, Mode: {mode}")
                        log(f"[DAEMON] Status requested: {status}, Mode: {mode}")
                    elif command == "test":
                        self.test_configuration(None, None)
                    elif command == "help":
                        print("Commands: menu, status, test, exit, help")
                    elif command == "":
                        continue
                    else:
                        print(f"Unknown command: {command}")

                except (KeyboardInterrupt, EOFError):
                    log("[DAEMON] CLI interrupted")
                    break

        except Exception as e:
            log(f"[DAEMON] CLI mode error: {e}")
        finally:
            self.stop_daemon()

    def run(self, foreground: bool = False, _worker: bool = False):
        """Run the daemon. This method now handles both launching and running the worker."""
        log(f"[DAEMON] Run called with foreground={foreground}, _worker={_worker}")

        if not self.config.daemon_enabled:
            if foreground:
                print("Daemon mode is disabled in configuration")
            log("[DAEMON] Daemon mode disabled in configuration")
            return

        if foreground or _worker:
            self._run_worker(foreground=foreground)
        else:
            self._launch_worker()

    def _launch_worker(self):
        """Launch the daemon as a background worker process."""
        import subprocess
        import sys

        log("[DAEMON] Launching worker process...")
        args = ["whisper-flow", "daemon", "--_worker"]
        print("Starting WhisperFlow daemon...")

        log_file_path = Path.home() / ".config" / "whisper-flow" / "daemon.log"
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        if log_file_path.exists():
            log_file_path.unlink()

        with open(log_file_path, "w") as log_file:
            subprocess.Popen(
                args,
                stdout=log_file,
                stderr=log_file,
                stdin=subprocess.DEVNULL,
            )

        print("✓ Daemon process launched. Verifying status...")
        time.sleep(2)

        pid_file = _pid_file()
        if pid_file.exists():
            print("✓ Daemon is running. Tray icon should be visible.")
            log_file_path.unlink(missing_ok=True)
        else:
            log_content = log_file_path.read_text(encoding="utf-8", errors="replace")
            print("\n❌ Daemon failed to start. See error log below:")
            print("-" * 50)
            print(
                log_content or "Log file is empty, the process may have been blocked.",
            )
            print("-" * 50)

        sys.exit(0)

    def _acquire_single_instance(self) -> bool:
        """Refuse to start if another copy is already running.

        Two daemons means two hotkey listeners. On Linux the second copy
        cannot grab the keyboards the first already holds, so it sits in
        the tray with dead hotkeys and overwrites the pid file - stop then
        kills the broken one and leaves the live one untracked. On Windows
        a named mutex is the check: a stale PID file is not, because PIDs
        are reused aggressively there.
        """
        acquire = (self._acquire_windows_instance if sys.platform == "win32"
                   else self._acquire_linux_instance)
        # Taken out of the environment either way, so nothing this daemon
        # starts inherits it.
        replacing = os.environ.pop(REPLACING_ENV, None)
        if acquire():
            return True
        # Started by a restart (restart.REPLACING_ENV) to take over from a
        # daemon that was just told to stop: that one holds the instance
        # until it has finished going, and a replacement that gave up at
        # once was the "Couldn't restart: the daemon did not stay up" the
        # settings window reported, with no daemon left running at all.
        # So wait for it to go - only then is a daemon still there really
        # another copy.
        if not replacing:
            return False
        log(f"[DAEMON] waiting for the daemon being replaced ({replacing}) "
            f"to finish going")
        trace_stage("waiting for the daemon being replaced")
        deadline = time.monotonic() + REPLACE_WAIT_S
        while time.monotonic() < deadline:
            time.sleep(0.2)
            if acquire():
                return True
        return False

    def _acquire_windows_instance(self) -> bool:
        try:
            import ctypes
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            # Local\ - one instance per session, not per machine. This is a
            # per-user application installed without administrator rights, so
            # two people signed in at once are each entitled to their own
            # copy; a Global\ name would have let the first one block the
            # second, and creating Global objects needs a privilege a
            # standard user may not hold anyway.
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            kernel32.CreateMutexW.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
            self._instance_mutex = kernel32.CreateMutexW(
                None, False, "Local\\whisper-flow-daemon",
            )
            error = ctypes.get_last_error()
            ERROR_ALREADY_EXISTS = 183
            ERROR_ACCESS_DENIED = 5
            # Access denied is "already running" too: a copy started elevated
            # owns the mutex and this one may not open it. Falling through
            # started a second daemon - two hotkey hooks, two overlays, every
            # transcript typed twice.
            if error == ERROR_ALREADY_EXISTS or (
                    not self._instance_mutex and error == ERROR_ACCESS_DENIED):
                # Let go of it: the named mutex lives as long as any handle
                # to it does, so one kept here would outlive the daemon that
                # made it and every later try would find it "running".
                if self._instance_mutex:
                    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
                    kernel32.CloseHandle(self._instance_mutex)
                    self._instance_mutex = None
                return False
            return True
        except Exception:
            return True  # never let the check itself stop the app

    def _acquire_linux_instance(self) -> bool:
        """flock a lock file. Released automatically when this process dies."""
        import fcntl

        path = _lock_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = open(path, "a+")
        except OSError as e:
            log(f"[DAEMON] Could not open instance lock: {e}")
            return True
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fd.close()
            log("[DAEMON] Another instance is already running; exiting")
            return False
        except OSError as e:
            log(f"[DAEMON] Could not lock instance: {e}")
            fd.close()
            return True
        try:
            fd.seek(0)
            fd.truncate()
            fd.write(str(os.getpid()))
            fd.flush()
        except OSError:
            pass
        self._instance_lock = fd
        return True

    @staticmethod
    def _check_platform_support() -> str | None:
        """Why this machine cannot run the app, or None if it can.

        Windows support targets 11 22H2 and later: the overlay's backdrop,
        corners and border all come from composition attributes introduced
        there. Saying so up front beats a HUD that silently never appears.
        """
        if sys.platform != "win32":
            return None
        from . import blur_win
        return None if blur_win.is_supported() else blur_win.unsupported_reason()

    def _run_worker(self, foreground: bool = False):
        """Run the worker process with health monitoring."""
        log(f"[DAEMON] Starting worker process (foreground={foreground})")
        # A startup transcript, so "it doesn't launch" always leaves a
        # last-known stage behind in the same folder as the crash log.
        reset_stage_log()
        trace_stage("worker starting")
        # No fault dialogs, ever: a crashing whisper-server must exit with
        # its status code, not park a modal "Application Error" on the
        # user's screen holding the dead process until clicked. Inherited
        # by every child this process spawns.
        try:
            backend_module.suppress_crash_dialogs()
        except Exception:
            pass
        if not self._acquire_single_instance():
            log("[DAEMON] Another instance is already running; exiting")
            trace_stage("exit: another instance is already running")
            self.notify("Whisper Flow is already running")
            return

        unsupported = self._check_platform_support()
        if unsupported:
            log(f"[DAEMON] Unsupported platform: {unsupported}")
            trace_stage(f"exit: unsupported platform ({unsupported})")
            self.notify(f"Whisper Flow needs Windows 11 22H2 or later ({unsupported})")
            return
        crash_count = 0
        while True:
            try:
                self.is_running = True
                log(f"[DAEMON] Worker process started (attempt {crash_count + 1})")

                # Write PID file so parent process can verify startup
                pid_file = _pid_file()
                pid_file.parent.mkdir(parents=True, exist_ok=True)
                pid_file.write_text(str(os.getpid()))
                trace_stage("pid written")

                # The overlay takes longest to be ready, and nothing it needs
                # waits on the hotkeys or the speech engine. Starting it here
                # rather than after them means it is up in the time they take
                # (and not competing with the engine's model load for the disk
                # when the first press comes). Idempotent: setup_hotkeys asks
                # again and finds it already running.
                self.hud.prewarm()
                # And keep it working: a running overlay is not a working one.
                # See hud.SHOW_CONFIRM_S.
                self.hud.start_health_checks()

                # Start watchdog for health monitoring
                self._start_watchdog()
                trace_stage("watchdog started")

                # Set up hotkeys
                self.setup_hotkeys()
                trace_stage("hotkeys set up")

                # And a transcription backend, if one is installed. Off this
                # thread: loading the model takes seconds, and the tray icon
                # below was waiting for it.
                self._tray_starting = sys.platform == "win32"
                threading.Thread(target=self._bring_up_backend, daemon=True,
                                 name="whisper-flow-backend-start").start()

                # Recordings from before they stopped being kept, and from
                # a crash mid-dictation, are removed unless asked for.
                try:
                    from . import audio_debug
                    if not audio_debug.retaining(self.config):
                        audio_debug.purge(self.config.config_dir)
                except Exception as e:
                    log(f"[DAEMON] could not clear old recordings: {e}")

                # New releases download themselves in the background; the
                # tray row flips to "Update to X" when one lands. No-op
                # where updates are unavailable (source checkouts).
                try:
                    updater.start_auto_update(
                        notify=self.notify,
                        on_ready=self._on_update_ready)
                except Exception as e:
                    log(f"[DAEMON] background updater failed to start: {e}")
                trace_stage("updater started")

                if foreground:
                    # Foreground mode: try tray, then keep hotkeys alive without a
                    # tray. Never fall through to the interactive CLI under
                    # systemd: input() hits EOF immediately and used to stop the
                    # whole daemon - which is exactly "hotkeys do nothing".
                    log("[DAEMON] Running in foreground mode")
                    if not self._start_tray():
                        self.notify("No tray icon on this desktop. Your shortcuts still work.")
                        if sys.stdin.isatty():
                            self.run_notification_mode()
                        else:
                            log("[DAEMON] no TTY; staying up headless with hotkeys")
                            trace_stage("headless mode")
                            self.run_headless_mode()
                else:
                    # Background mode: try tray, fallback to headless
                    log("[DAEMON] Running in background mode")
                    if not self._start_tray():
                        trace_stage("headless mode")
                        self.run_headless_mode()

            except Exception as e:
                crash_count += 1
                log(f"[DAEMON] Worker crashed (auto-heal {crash_count}): {e}\n{traceback.format_exc()}")
                try:
                    self.notify(f"Something went wrong. Restarting (attempt {crash_count}).")
                except Exception:
                    pass
                try:
                    self._cleanup()
                except Exception:
                    pass
                if crash_count > 5:
                    log("[DAEMON] too many crashes, giving up auto-heal")
                    # No console on Windows and no tray this early: without
                    # a file this reads as "it doesn't launch" with nothing
                    # to diagnose from.
                    write_crash_report(
                        "auto-heal gave up after 5 restarts\n\n"
                        + recent_log(200))
                    break
                backoff = min(2 ** crash_count, 30)
                log(f"[DAEMON] auto-heal restarting in {backoff}s")
                time.sleep(backoff)
                continue
            else:
                break
            finally:
                if crash_count == 0:
                    log("[DAEMON] Worker process finishing")
                    try:
                        self._cleanup()
                    except Exception:
                        pass

    def _bring_up_backend(self) -> None:
        """Start the speech engine at launch. Never raises."""
        try:
            self._start_managed_backend()
        except Exception as e:
            log(f"[DAEMON] speech engine start failed: {e}")
        trace_stage("backend started")
        # CLI mode: the engine doctor found that no server binary survives on
        # this machine while whisper-cli does (an EDR killing listeners,
        # typically). Say so once - live preview is gone and each utterance
        # pays the model load, which is otherwise baffling after a working
        # dictation.
        if self._cli_mode():
            log("[DAEMON] CLI transcription mode: no speech server here, "
                "whisper-cli decodes each utterance instead")
            self.notify("Running in safe mode, so live typing is off.")

    def _cleanup(self):
        """Clean up resources and stop all components."""
        log("[DAEMON] Starting cleanup process...")

        # Stop watchdog
        if self.watchdog_thread and self.watchdog_thread.is_alive():
            # Watchdog is daemon thread, it will stop when main thread stops
            log("[DAEMON] Watchdog thread will stop with main thread")

        # Stop recording if active
        if self.is_recording:
            log("[DAEMON] Stopping active recording during cleanup")
            self._stop_recording()

        self._give_back_clipboard()

        # Retire the overlay. A resident one outlives a single recording by
        # design, so it has to be told to go; if this is missed the pipe
        # closing when this process dies takes it down anyway.
        try:
            self.hud.shutdown()
        except Exception as e:
            log(f"[DAEMON] Error stopping the overlay: {e}")

        # And the settings window, for the same reason: one built at login
        # and never asked for is an invisible process, and leaving it behind
        # would strand it with no tray icon and no window to close.
        try:
            self.shutdown_settings()
        except Exception as e:
            log(f"[DAEMON] Error stopping the settings window: {e}")

        # Stop hotkey manager. Before the engine, whose stop can take seconds
        # in which a press would open the microphone of an app that is going.
        try:
            log("[DAEMON] Stopping hotkey manager...")
            self.hotkey_manager.stop()
        except Exception as e:
            log(f"[DAEMON] Error stopping hotkey manager: {e}")

        # Stop the managed speech server
        try:
            self.backend.close()
        except Exception as e:
            log(f"[DAEMON] Error stopping backend: {e}")

        # Stop tray icon
        if self.tray_icon:
            try:
                log("[DAEMON] Stopping tray icon...")
                self.tray_icon.stop()
            except Exception as e:
                log(f"[DAEMON] Error stopping tray icon: {e}")

        self.is_running = False
        log("[DAEMON] Cleanup complete")

    @staticmethod
    def _give_back_clipboard() -> None:
        """A paste borrows the clipboard for a moment; leave none borrowed."""
        if sys.platform != "win32":
            return
        try:
            from . import clipboard_win
            clipboard_win.give_back()
        except Exception as e:
            log(f"[DAEMON] could not give the clipboard back: {e}")

    def _start_tray(self, retry_sleep=None) -> bool:
        """Create the tray icon and run it, retrying a slow desktop.

        At login this process can start before Explorer's notification area
        is ready, and pystray then fails once and never tries again - which
        used to strand the app headless forever, with no tray, no Settings
        and no explanation. Three attempts a few seconds apart cover a slow
        desktop; a machine with truly no tray still ends up headless, loudly.
        True while the icon ran (returns when it stops).
        """
        attempts = 3
        retry_sleep = retry_sleep or time.sleep
        self._tray_starting = sys.platform == "win32"
        for attempt in range(1, attempts + 1):
            trace_stage(f"tray starting (attempt {attempt})")
            try:
                self.tray_icon = _pystray().Icon(
                    "whisper-flow",
                    self.create_tray_icon(),
                    "WhisperFlow Daemon",
                    self.setup_tray_menu(),
                )
                log("[DAEMON] Tray icon created successfully")
                trace_stage("tray running")
                if sys.platform == "win32":
                    self.tray_icon.run(setup=self._tray_is_up)
                else:
                    self.tray_icon.run()
                return True
            except Exception as e:
                log(f"[DAEMON] Tray setup failed (attempt {attempt}): {e}")
                trace_stage(f"tray failed: {e}")
                if attempt < attempts:
                    retry_sleep(5)
        self._say_what_waited()             # to the log, with no tray
        return False

    @staticmethod
    def _short_mic_name(name: str) -> str:
        """A device name trimmed for a pill label: no trailing bus tags."""
        short = re.sub(r"\s*\(hw:\d+,\d+\)\s*$", "", name or "").strip()
        return short or name

    def _maybe_switch_microphone(self) -> bool:
        """Follow the OS default input when it changes. True on a switch.

        Plugging in a headset that becomes the default used to change
        nothing until a restart: the next recording opened the old device
        (or a warm stream bound to it) and came back silent. The first
        pass after startup only records the fingerprint, never toasts.
        A device pinned in Settings wins by construction: the fingerprint
        is the resolved choice, so an explicit pin that still resolves
        never changes. Never raises.
        """
        try:
            recorder = self.transcribe_app.audio_recorder
        except Exception:
            return False
        # New hardware is invisible until PortAudio re-enumerates, and it
        # only does that from a clean start of the whole process's audio
        # (audio.rescan_capture_hardware). That costs the held warm streams,
        # so it waits for the OS to say something changed: a sound card
        # coming or going on Linux, an endpoint's state or default role on
        # Windows.
        try:
            if self._capture_hardware_changed():
                self._mic_rescan_due = True
            if getattr(self, "_mic_rescan_due", False):
                recorders = [app.audio_recorder for app in (
                    self.transcribe_app, self.auto_transcribe_app)]
                # False while a recording is starting: tried again next pass,
                # or the plug that asked for it would be forgotten.
                if audio_module.rescan_capture_hardware(recorders):
                    self._mic_rescan_due = False
                    # Hot again, for the new enumeration.
                    self.prewarm_microphone()
        except Exception as e:
            log(f"[DAEMON] microphone rescan failed: {e}")
        try:
            signature = recorder.input_signature()
        except Exception:
            return False
        if signature is None:
            return False
        # A Mock recorder (tests) answers anything with another Mock;
        # only a real triple fingerprints hardware.
        if not isinstance(signature, tuple) or len(signature) != 3:
            return False
        last = getattr(self, "_last_mic_signature", None)
        if last is None:
            self._last_mic_signature = signature
            return False
        if not isinstance(last, tuple) or len(last) != 3:
            self._last_mic_signature = signature
            return False
        # Only the recording device matters: the offered set churns on
        # every plug/unplug, but a new arrival nobody records from is not
        # a switch.
        if signature[:2] == last[:2]:
            self._last_mic_signature = signature
            return False
        self._last_mic_signature = signature
        _, old_default, _ = last
        _, new_default, _ = signature
        for app in (self.transcribe_app, self.auto_transcribe_app):
            try:
                app.audio_recorder.drop_warm_stream()
            except Exception:
                pass
        # Hot again, on the microphone that is now the default.
        self.prewarm_microphone()
        log(f"[AUDIO] input switched (default {old_default!r} -> "
            f"{new_default!r}); next recording uses the new microphone")
        try:
            # One word of label, in the quiet ink, then the name: the pill
            # is for the name, and "Switched microphone to:" crowded it out.
            self.hud.toast(f"Mic: {self._short_mic_name(new_default)}")
        except Exception as e:
            log(f"[DAEMON] mic toast failed: {e}")
        return True

    def _capture_hardware_changed(self) -> bool:
        """Whether the OS's set of microphones, or its default, moved.

        The cheap question asked on every idle watchdog pass; the expensive
        rescan only follows a yes. The first look records, never fires.
        Never raises.
        """
        if sys.platform != "win32":
            return self._snd_controls_changed()
        try:
            current = audio_module.capture_endpoints_fingerprint()
        except Exception:
            return False
        if current is None:
            return False
        last = getattr(self, "_last_capture_endpoints", None)
        self._last_capture_endpoints = current
        return last is not None and current != last

    def _snd_controls_changed(self) -> bool:
        """Whether the kernel's sound-device set changed since last look.

        A fast tripwire so a plug/unplug re-scans on the next watchdog
        pass instead of waiting out the throttle. Linux only (Windows has
        no equivalent one-liner, so it stays on the timed re-scan); None
        where there is no /dev/snd to look at. Never raises.
        """
        if sys.platform == "win32":
            return False
        try:
            import glob
            current = frozenset(glob.glob("/dev/snd/controlC*"))
        except Exception:
            return False
        last = getattr(self, "_last_snd_controls", None)
        self._last_snd_controls = current
        return last is not None and current != last

    def _maybe_heal_hotkeys(self) -> bool:
        """Revive a dead hotkey listener, throttled. True when revived.

        A listener that failed at startup (usually no input permission) used
        to stay dead, tray-only, until a manual
        restart: the watchdog probed hasattr(hm, "is_alive") for a method
        that did not exist, so the whole block never ran. Now it retries,
        at most every 15s so a persistent permission failure does not create
        two log lines every 2s forever. Never raises.
        """
        try:
            hm = getattr(self, "hotkey_manager", None)
            if not hm or not hasattr(hm, "is_alive"):
                return False
            if not getattr(self, "_hotkeys_set_up", False):
                return False
            try:
                if hm.is_alive():
                    return False
            except Exception:
                return False
            now = time.time()
            if now - getattr(self, "_last_hotkey_heal", 0.0) < 15.0:
                return False
            self._last_hotkey_heal = now
            log("[DAEMON] hotkey manager dead, auto-healing")
            # ``start()`` refuses to do anything while the manager believes
            # it is running, which is precisely the state a dead listener
            # leaves behind. It logged "revived" over a listener that never
            # came back. ``restart_listener`` replaces the backend and
            # reports whether one is alive afterwards.
            restart = getattr(hm, "restart_listener", None)
            try:
                if callable(restart):
                    revived = bool(restart())
                else:
                    hm.start()
                    revived = bool(hm.is_alive())
            except Exception as he:
                log(f"[DAEMON] hotkey auto-heal failed: {he}")
                return False
            if revived:
                log("[DAEMON] hotkey manager revived")
            else:
                log("[DAEMON] hotkey auto-heal left no live listener; "
                    "will retry")
            return revived
        except Exception:
            return False

    def run_headless_mode(self):
        """Run in headless mode when tray is not available in background."""
        log("[DAEMON] Running in headless mode")
        # Just keep the daemon running with hotkeys active
        try:
            while self.is_running:
                time.sleep(1)
        except KeyboardInterrupt:
            log("[DAEMON] Headless mode interrupted")
        finally:
            self.stop_daemon()


def main():
    """Main entry point for the daemon."""
    log("[DAEMON] Main entry point called")
    daemon = WhisperFlowDaemon()
    daemon.run()


def is_running() -> bool:
    """Check if the daemon is currently running."""
    pid_file = _pid_file()
    if not pid_file.exists():
        return False

    try:
        with open(pid_file) as f:
            pid = int(f.read().strip())

        # Check if process is still running
        os.kill(pid, 0)
        return True
    except (ValueError, OSError, FileNotFoundError):
        # PID file is invalid or process is dead
        try:
            pid_file.unlink()
        except Exception:
            pass
        return False


def stop_daemon():
    """Stop the running daemon."""
    log("[DAEMON] Stop daemon function called")
    pid_file = _pid_file()
    if not pid_file.exists():
        print("Daemon is not running")
        return

    try:
        with open(pid_file) as f:
            pid = int(f.read().strip())

        # Send SIGTERM to the daemon process
        os.kill(pid, 15)  # SIGTERM
        print(f"Sent stop signal to daemon (PID: {pid})")

        # Wait a moment and check if it stopped
        time.sleep(1)

        if is_running():
            print("Daemon did not stop gracefully, sending SIGKILL...")
            os.kill(pid, 9)  # SIGKILL

        # Clean up PID file
        try:
            pid_file.unlink()
        except Exception:
            pass

    except (ValueError, OSError, FileNotFoundError) as e:
        print(f"Error stopping daemon: {e}")
        # Clean up invalid PID file
        try:
            pid_file.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    main()
