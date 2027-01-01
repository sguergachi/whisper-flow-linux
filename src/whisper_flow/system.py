"""System integration functionality for whisper-flow."""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from .config import Config
from . import atspi_target, type_inject
from .logging import log

IS_WINDOWS = sys.platform == "win32"
if IS_WINDOWS:  # pragma: no cover - platform dependent
    from . import system_win


class SystemManager:
    """System integration manager for notifications, clipboard, and window operations."""

    def __init__(self, config: Config):
        """Initialize system manager.

        Args:
            config: Configuration object

        """
        self.config = config
        self._wayland = os.environ.get("WAYLAND_DISPLAY", "") != ""
        self._xdg_session = os.environ.get("XDG_SESSION_TYPE", "")
        self._saved_window = None
        # (window, control) of the field the dictation began in, when locked on.
        self._locked_target = None
        self._field_lock = None
        self._last_notified: dict[str, float] = {}
        # Optional provider answering whether the active hotkey backend's
        # shortcuts are consumed by the compositor (portal global shortcuts
        # are; observed keys are not). Set by the daemon; when True, pastes
        # skip the Alt-menu repair, which would otherwise send a stray
        # Escape into the user's editor for a chord no app ever saw.
        self.hotkey_consumer = None
        # Optional provider of the tray icon, once it is on screen. Set by
        # the daemon, the only process with one.
        self.tray = None

    def notify(self, message: str) -> None:
        """Send a desktop notification, unless it is a repeat.

        A failure that recurs - a mic that will not open, a transcription
        server that is down - fires this on every attempt, and on Windows each
        would be a toast of its own. Identical messages are suppressed for a
        short window so a persistent fault stays one notification.

        Args:
            message: Notification message

        """
        if not self.should_notify(message):
            return

        if IS_WINDOWS:
            # The tray icon's own balloon, or the log. Never a helper process:
            # this used to start a hidden PowerShell per message, which is
            # what endpoint protection is there to look for.
            tray = self.tray() if self.tray is not None else None
            if tray is not None:
                try:
                    tray.notify(message, "Whisper Flow")
                    return
                except Exception as e:
                    log(f"[NOTIFY] the tray could not show it: {e}")
            log(f"[NOTIFY] {message}")
            return
        if shutil.which("notify-send"):
            subprocess.Popen(
                [
                    "notify-send",
                    f"--expire-time={self.config.notification_timeout}",
                    "Whisper Flow",
                    message,
                ],
            )
        else:
            print(f"[Whisper-Flow] {message}")

    def should_notify(self, message: str) -> bool:
        """Whether this message should be shown, or is a recent repeat.

        Shared with the tray notification path so both obey one rate limit.
        """
        if not getattr(self.config, "notifications_enabled", True):
            return False
        now = time.monotonic()
        window = getattr(self.config, "notification_min_interval", 5.0)
        last = self._last_notified.get(message)
        if last is not None and now - last < window:
            return False
        self._last_notified[message] = now
        if len(self._last_notified) > 64:      # bounded; these are short-lived
            cutoff = now - window
            self._last_notified = {
                k: v for k, v in self._last_notified.items() if v > cutoff
            }
        return True

    MODIFIER_CODES = ["29", "97", "56", "100", "125", "126", "42", "54"]

    def _ydotool_available(self) -> bool:
        """Check if ydotoold is reachable (returns True/False, never auto-starts it)."""
        sock = os.environ.get(
            "YDOTOOL_SOCKET",
            os.path.join(os.environ.get("XDG_RUNTIME_DIR", ""), ".ydotool_socket"),
        )
        return bool(sock) and os.path.exists(sock)

    def _ydotool_paste(self) -> bool:
        """Paste clipboard contents using ydotool with explicit modifier cleanup.

        Uses separate key-down/key-up events to avoid stuck keys in the
        uinput virtual device if ydotool is interrupted mid-operation.
        """
        if not self._ydotool_available():
            return False
        try:
            # Release all modifiers to clear any stuck state
            clear_codes = [f"{c}:0" for c in self.MODIFIER_CODES]
            subprocess.run(["ydotool", "key", *clear_codes], check=False)

            # Ctrl+V with explicit down/up sequence
            result = subprocess.run(
                ["ydotool", "key", "29:1", "47:1", "47:0", "29:0"],
                capture_output=True,
            )
            if result.returncode != 0:
                return False

            # Release Ctrl again (safety net)
            subprocess.run(["ydotool", "key", "29:0", "97:0"], check=False)
            return True
        except Exception:
            return False

    def _wtype_paste(self) -> bool:
        """Paste clipboard contents using wtype (Wayland-native keyboard simulator)."""
        if not shutil.which("wtype"):
            return False
        try:
            result = subprocess.run(
                ["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"],
                capture_output=True,
            )
            return result.returncode == 0
        except Exception:
            return False

    @staticmethod
    def _hotkey_is_modifier_only_alt(hotkey: str) -> bool:
        """Whether a hotkey can leave an application's Alt menu focused.

        A read-only global observer deliberately lets the physical shortcut
        reach the focused application.  Electron and other Linux toolkits use
        a released Alt key to move focus from the editor into their menu bar.
        That is only a concern for modifier-only chords: a chord containing a
        regular key is handled as an ordinary accelerator instead.
        """
        aliases = {
            "control": "ctrl",
            "ctl": "ctrl",
            "win": "super",
            "windows": "super",
            "meta": "super",
            "option": "alt",
        }
        modifiers = {
            "ctrl", "left_ctrl", "right_ctrl",
            "alt", "left_alt", "right_alt", "alt_gr", "altgr",
            "super", "left_super", "right_super",
            "shift", "left_shift", "right_shift",
        }
        parts = [
            aliases.get(part.strip().lower(), part.strip().lower())
            for part in hotkey.split("+") if part.strip()
        ]
        return (bool(parts)
                and all(part in modifiers for part in parts)
                and any(part in {"alt", "left_alt", "right_alt"}
                        for part in parts))

    def _repair_modifier_only_alt_focus(self) -> bool:
        """Dismiss the menu focus caused by a fail-open Alt-only chord.

        Escape is sent only for the configured modifier-only Alt transcription
        hotkey.  It is delayed until transcription is complete, so all of the
        user's physical shortcut keys have long since been released.
        """
        hotkey = getattr(self.config, "hotkey_transcribe", "")
        if not self._hotkey_is_modifier_only_alt(hotkey):
            return False
        try:
            consumed = self.hotkey_consumer
            if callable(consumed) and consumed():
                return False
        except Exception:
            pass

        try:
            if self._ydotool_available():
                clear_codes = [f"{code}:0" for code in self.MODIFIER_CODES]
                subprocess.run(
                    ["ydotool", "key", *clear_codes],
                    check=False, capture_output=True,
                )
                result = subprocess.run(
                    ["ydotool", "key", "1:1", "1:0"],
                    check=False, capture_output=True,
                )
                if result.returncode == 0:
                    time.sleep(0.05)
                    log("[PASTE] dismissed modifier-only Alt menu focus")
                    return True
            if shutil.which("wtype"):
                result = subprocess.run(
                    ["wtype", "-k", "Escape"],
                    check=False, capture_output=True,
                )
                if result.returncode == 0:
                    time.sleep(0.05)
                    log("[PASTE] dismissed modifier-only Alt menu focus")
                    return True
        except Exception as exc:
            log(f"[PASTE] could not dismiss Alt menu focus: {exc}")
        return False

    def _xdotool_paste_if_target_is_x11(self, target_window: str | None) -> bool:
        """Use XTest when KWin's active target is an XWayland window.

        ydotool travels through the compositor's virtual input path.  Electron
        under XWayland can silently discard that event while the helper still
        exits successfully.  XTest is the native path for those windows.  PID
        matching prevents an X event from being sent when a native Wayland
        window (represented by XWayland's focus proxy) is actually in front.
        """
        if (not target_window or not shutil.which("xdotool")
                or not self._kdotool_available()):
            return False
        try:
            target = subprocess.run(
                ["kdotool", "getwindowpid", target_window],
                check=False, capture_output=True, text=True, timeout=5,
            )
            active = subprocess.run(
                ["xdotool", "getactivewindow"],
                check=False, capture_output=True, text=True, timeout=5,
            )
            if target.returncode != 0 or active.returncode != 0:
                return False
            target_pid = target.stdout.strip()
            active_xid = active.stdout.strip()
            if not target_pid or not active_xid:
                return False
            active_pid = subprocess.run(
                ["xdotool", "getwindowpid", active_xid],
                check=False, capture_output=True, text=True, timeout=5,
            )
            if (active_pid.returncode != 0
                    or active_pid.stdout.strip() != target_pid):
                return False

            result = subprocess.run(
                ["xdotool", "key", "ctrl+v"],
                check=False, capture_output=True, timeout=5,
            )
            return result.returncode == 0
        except Exception:
            return False

    def _wtype_type(self, text: str) -> bool:
        """Type text directly using wtype (Wayland-native keyboard simulator)."""
        if not shutil.which("wtype"):
            return False
        try:
            result = subprocess.run(
                ["wtype", text],
                capture_output=True,
            )
            if result.returncode != 0:
                log(f"[PASTE] wtype type failed: {result.stderr.decode(errors='replace')}")
            return result.returncode == 0
        except Exception as e:
            log(f"[PASTE] wtype type error: {e}")
            return False

    def save_active_window(self) -> None:
        """Remember where the dictation was started, to type back into it.

        On Windows this was never recorded at all - the only implementation
        was kdotool's, which does not exist there - so every Windows paste
        went to whatever happened to be focused when the transcript arrived.
        """
        if IS_WINDOWS:
            self._saved_window = system_win.foreground_window() or None
            # The field as well as the window, when locking on: that is what
            # the words are delivered to if the user clicks away.
            release = getattr(system_win, "release_target", None)
            if release is not None and self._locked_target is not None:
                release(self._locked_target)
            self._locked_target = (system_win.capture_target()
                                   if self._lock_on() else None)
            return
        self._saved_window = self._get_active_window()
        # Locked on: the window, to know whether the dictation is still where
        # it started (kdotool on KDE, hyprctl on Hyprland, swaymsg on Sway,
        # xdotool on X11), and the field itself, looked up in the background
        # because walking an app's accessibility tree is slow.
        if self._lock_on():
            self._locked_target = self._active_target()
            if self._field_lock is None:
                self._field_lock = atspi_target.FieldLock()
            self._field_lock.start()
        else:
            self._locked_target = None

    def _lock_on(self) -> bool:
        """Whether dictation is to stay with the field it started in.

        `is True`: a config that is not a real one answers every attribute with
        something truthy.
        """
        return getattr(self.config, "lock_on_target", False) is True

    def _locked_delivery(self, text: str, hop: bool):
        """Deliver to the locked field. None when this is not a locked dictation."""
        if not (IS_WINDOWS and self._lock_on() and self._locked_target):
            return None
        return system_win.deliver_to_target(text, self._locked_target, hop=hop)

    def release_stuck_modifiers(self) -> None:
        """Let go of any modifier this app is holding down.

        Typing releases the push-to-talk modifiers so dictated text is not
        read as shortcuts, then presses back the ones the user is still
        holding. If the user let go during that injection their own key-up
        landed on an already-released key, and the press that followed has
        no release coming - so Windows believes, say, Super is down, and the
        next Shift is Win+Shift.

        Called when a dictation ends, which is the last moment any of it can
        still be wanted.
        """
        if not IS_WINDOWS:
            return
        try:
            system_win.release_injected_modifiers()
        except Exception as e:
            log(f"[PASTE] could not release the modifiers we were holding: {e}")

    def _restore_saved_focus(self) -> None:
        """Bring the window the user dictated into back to the front.

        Only when focus has actually moved elsewhere. Calling it regardless
        would be a no-op in the normal case, but this runs between the words
        of a live dictation and there is no reason to touch the foreground
        window on every committed phrase.
        """
        if not IS_WINDOWS or not self._saved_window:
            return True
        fg = system_win.foreground_window()
        if fg == self._saved_window:
            return True
        # The HUD is topmost and may have become the foreground if it stole
        # focus on show (present() activates by default). It is not the user
        # having clicked away; treat it as still in the saved window and
        # restore focus before typing. The HUD is identified by title so we
        # do not mistake a real user switch for our own overlay.
        try:
            if fg and system_win.window_process_name(fg) == "" and "whisper-flow-hud" in system_win.describe_foreground():
                # Fall through to focus_window below.
                pass
            elif fg and system_win.describe_foreground().find("whisper-flow-hud") != -1:
                pass
        except Exception:
            pass
        if system_win.focus_window(self._saved_window):
            return True
        # The Start menu is the one refusal that can be undone. It holds the
        # foreground against SetForegroundWindow for as long as it is open,
        # so every pass of a live dictation found it there and held its words
        # back - a whole utterance spoken into a menu the user did not ask
        # for. Closing it costs one keystroke and gives the dictation its
        # window back, so it is worth trying before reporting the refusal.
        if (system_win.dismiss_start_menu()
                and system_win.focus_window(self._saved_window)):
            log("[PASTE] the Start menu had the foreground; closed it and "
                "carried on where the dictation started")
            return True
        # Name what is in front instead. "Would not come back" says a window
        # refused, not which one refused it, and the answer decides what this
        # is: the overlay taking focus is our own bug, the Start menu is
        # Windows opening on a Super release, and anything else is the user
        # having clicked away mid-sentence.
        log(f"[PASTE] {system_win.describe_foreground()} is in front and the "
            f"window this dictation started in will not come back; "
            f"holding the text rather than typing it there")
        return False

    def _kdotool_available(self) -> bool:
        return shutil.which("kdotool") is not None

    def _is_overlay_window(self, window_id: str | None) -> bool:
        """Whether a KWin window id is our own pill overlay.

        The overlay is a keyboard-inert layer surface, but a compositor that
        nonetheless makes it the active window must not receive a paste meant
        for the field the user was typing in. Only a window that names itself
        as the HUD counts; an unreadable name is just an ordinary app.
        """
        if not window_id or not self._kdotool_available():
            return False
        for command in ("getwindowname", "getwindowclassname"):
            try:
                result = subprocess.run(
                    ["kdotool", command, window_id],
                    check=False, capture_output=True, text=True, timeout=2,
                )
                if result.returncode == 0:
                    name = result.stdout.strip().lower()
                    if "whisper-flow-hud" in name or "hud_app" in name:
                        return True
            except Exception:
                pass
        return False

    def _active_target(self):
        """The window in front, as (tool, id), or None when none can tell.

        The tool is part of the answer: a KWin id means nothing to xdotool and
        the other way round, so a window is only ever brought back by the tool
        that named it.
        """
        window = self._get_active_window()
        if window:
            return ("kdotool", window)
        if shutil.which("hyprctl") and os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
            data = self._run_json(["hyprctl", "activewindow", "-j"])
            address = data.get("address") if isinstance(data, dict) else None
            return ("hyprctl", address) if address else None
        if shutil.which("swaymsg") and os.environ.get("SWAYSOCK"):
            node = self._focused_sway_node(
                self._run_json(["swaymsg", "-t", "get_tree", "-r"]))
            return ("swaymsg", str(node["id"])) if node else None
        if self._is_wayland() or not shutil.which("xdotool"):
            return None
        try:
            result = subprocess.run(
                ["xdotool", "getactivewindow"],
                capture_output=True, text=True, timeout=5,
            )
        except Exception:
            return None
        window = result.stdout.strip() if result.returncode == 0 else ""
        return ("xdotool", window) if window else None

    @staticmethod
    def _run_json(command: list[str]):
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    timeout=5)
            return json.loads(result.stdout) if result.returncode == 0 else None
        except Exception:
            return None

    @classmethod
    def _focused_sway_node(cls, tree):
        """The focused window in a sway tree, or None."""
        if not isinstance(tree, dict):
            return None
        for child in (tree.get("nodes") or []) + (tree.get("floating_nodes") or []):
            found = cls._focused_sway_node(child)
            if found:
                return found
        if tree.get("focused") and tree.get("type") in ("con", "floating_con"):
            return tree
        return None

    def _linux_locked_delivery(self, text: str):
        """Deliver to the locked field without touching focus.

        None: not locked on, or the dictation is where it started, so type as
        usual. True: the words went into the field through the accessibility
        bus. False: focus is elsewhere and the field cannot be reached, so the
        words are held (live) or kept on the clipboard (closing text) - never
        typed into whatever is in front, and never by switching windows.
        """
        if IS_WINDOWS or not self._lock_on() or self._field_lock is None:
            return None
        if self._locked_target is not None:
            if self._active_target() == self._locked_target:
                return None
        elif not self._field_lock.locked() or self._field_lock.has_focus():
            return None
        if self._field_lock.insert(text):
            return True
        log("[PASTE] focus has moved off the locked field and it cannot be "
            "reached without a focus change; holding the words")
        return False


    def _get_active_window(self) -> str | None:
        """Get the UUID of the currently active window via kdotool."""
        if not self._kdotool_available():
            return None
        try:
            result = subprocess.run(
                ["kdotool", "getactivewindow"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                log(f"[PASTE] kdotool getactivewindow failed: {result.stderr}")
                return None
            uuid = result.stdout.strip()
            return uuid if uuid else None
        except Exception:
            return None

    def active_window_center(self) -> tuple[int, int] | None:
        """Centre point of the saved (or current) window, in compositor coords.

        Used to put the HUD on the screen the user is actually dictating into;
        a Wayland client cannot work that out for itself.

        On Windows this went through kdotool like everything else here, which
        does not exist there, so it always answered None - and the overlay,
        given nothing to go on, showed on whichever monitor GDK happened to
        list first for the whole session.
        """
        if IS_WINDOWS:
            # The saved window first, then whatever is in front. The saved
            # one is from the last recording and may be closed by now, and a
            # window that is gone has no rectangle - falling back keeps the
            # pill on the right screen instead of on the first one GDK lists.
            return (system_win.window_center(self._saved_window)
                    or system_win.window_center(
                        system_win.foreground_window()))

        window_id = self._saved_window or self._get_active_window()
        if not window_id or not self._kdotool_available():
            return None
        try:
            result = subprocess.run(
                ["kdotool", "getwindowgeometry", window_id],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                return None
            pos = size = None
            for line in result.stdout.splitlines():
                line = line.strip()
                if line.startswith("Position:"):
                    pos = line.split(":", 1)[1].strip().split(",")
                elif line.startswith("Geometry:"):
                    size = line.split(":", 1)[1].strip().split("x")
            if not pos or not size:
                return None
            x, y = int(float(pos[0])), int(float(pos[1]))
            w, h = int(float(size[0])), int(float(size[1]))
            return x + w // 2, y + h // 2
        except Exception:
            return None

    def _activate_window(self, window_id: str) -> bool:
        """Activate a window by its UUID via kdotool."""
        if not self._kdotool_available() or not window_id:
            return False
        try:
            result = subprocess.run(
                ["kdotool", "windowactivate", window_id],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode != 0:
                log(f"[PASTE] kdotool activate failed: {result.stderr}")
                return False
            return True
        except Exception:
            return False

    def _activate_window_and_wait(self, window_id: str,
                                  timeout: float = 1.0) -> bool:
        """Restore the dictation target and wait for KWin to confirm it.

        ``kdotool windowactivate`` only queues an activation request.  Typing
        immediately after its successful exit races KWin and can send the
        whole transcript to the HUD (or another window) before focus moves.
        """
        if not window_id:
            return False
        if self._get_active_window() == window_id:
            return True
        if not self._activate_window(window_id):
            return False
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._get_active_window() == window_id:
                return True
            time.sleep(0.025)
        log("[PASTE] target window did not receive focus; preserving text "
            "on the clipboard instead of typing into the wrong window")
        return False

    def paste_text(self, text: str) -> bool:
        """Paste text into the current application.

        Args:
            text: Text to paste

        Returns:
            True if successful, False otherwise

        """
        try:
            log(f"[PASTE] Text to paste ({len(text)} chars): {text[:80]}...")

            if IS_WINDOWS:
                sanitized = text.replace("\n", " ")
                locked = self._locked_delivery(sanitized, hop=True)
                if locked:
                    return True
                if locked is False:
                    # Locked on, and the field could not be reached. Typing
                    # it wherever focus is now is the one thing locking on
                    # exists to prevent - it is what Windows did, the whole
                    # transcript landing in the window the user had moved
                    # to. Kept on the clipboard instead, as on Linux.
                    log("[PASTE] the locked field could not be reached; "
                        "the text is on the clipboard, not typed elsewhere")
                    system_win.copy_to_clipboard(sanitized)
                    return False
                # Not refused when the window will not come back: this is the
                # closing transcript and there is no next pass to hold it for.
                self._restore_saved_focus()
                if system_win.type_text(sanitized):
                    return True
                # type_text already copied to clipboard and tried WM_PASTE +
                # Ctrl+V via SendInput (both can be blocked by UIPI). The text
                # is at least on the clipboard for a manual paste; retrying a
                # blocked Ctrl+V here would not help.
                if system_win.copy_to_clipboard(sanitized):
                    # One more WM_PASTE attempt against the saved window; it
                    # is not synthetic input and may succeed where SendInput
                    # did not. If it still fails the clipboard is the deliverable.
                    try:
                        if system_win._paste_via_message():  # type: ignore[attr-defined]
                            return True
                    except Exception:
                        pass
                    log("[PASTE] text left on clipboard for manual paste")
                return False

            locked = self._linux_locked_delivery(text.replace('\n', ' '))
            if locked is True:
                return True
            if locked is False:
                self.copy_to_clipboard(text.replace('\n', ' '))
                return False
            return self._paste_linux(text)
        except Exception as e:
            log(f"Error pasting text: {e}")
            return False

    def _paste_linux(self, text: str) -> bool:
        """Paste into the focused window on Wayland or X11."""
        if self._is_wayland():
            sanitized = text.replace('\n', ' ')

            # The field focused right now is the target. Without Lock to
            # starting field the user may have moved to another field on
            # purpose, and with it a moved focus never reaches this path
            # (the AT-SPI delivery above handles it). The only window that
            # must not receive the paste is our own overlay: when it has
            # taken the compositor's active-window slot, put the saved window
            # back in front first.
            target_window = (self._get_active_window()
                             if self._kdotool_available() else None)
            if target_window and self._is_overlay_window(target_window):
                if (not self._saved_window
                        or not self._activate_window_and_wait(
                            self._saved_window)):
                    self.copy_to_clipboard(sanitized)
                    return False
                target_window = self._saved_window
            if not target_window:
                target_window = self._saved_window

            self._repair_modifier_only_alt_focus()

            # Preserve master's clipboard path for Electron/XWayland,
            # after confirming that the focused target owns focus.
            if self.copy_to_clipboard(sanitized):
                if self._xdotool_paste_if_target_is_x11(target_window):
                    log("[PASTE] clipboard paste keystroke sent with xdotool")
                    return True
                if self._send_paste_keystroke():
                    return True

            log("[PASTE] clipboard paste failed, trying direct typing")
            return self._type_wayland(sanitized, prefer_wtype=True)

        if shutil.which("xdotool"):
            subprocess.run(
                ["xdotool", "key", "--clearmodifiers", "ctrl+v"],
                check=False,
            )
            return True

        return False

    def type_text(self, text: str, only_where_it_started: bool = False,
                  final: bool = False) -> bool:
        """Type text into the window this dictation was started in.

        `only_where_it_started` refuses rather than typing somewhere else.
        Off by default, because for the closing transcript half a transcript
        somewhere beats none anywhere - it is the last chance those words
        get. Live transcription sets it: those words get another chance on
        every pass and again at the end, so typing them into whatever
        happens to be in front buys nothing and is how a dictation ended up
        in the Start menu's search box.

        Used by live transcription, which appends to what the user is already
        looking at, and for the tail that follows the closing pass. It does
        not touch the clipboard.

        It used to trust the current focus outright, on the grounds that
        stealing it mid-sentence would fight the user. That holds while the
        words keep up with the speaking; it stops holding for the tail, which
        is typed whenever the closing transcription finishes - and on a
        machine where that took twenty seconds, the utterance landed in
        whatever the user had clicked into since. Restoring focus only when it
        has moved keeps the ordinary case untouched.
        """
        if not text:
            return True
        sanitized = text.replace("\n", " ")
        if IS_WINDOWS:
            # Locked on: the field the dictation began in, not whatever is in
            # front. Live words go to a native field wherever focus is and are
            # otherwise held; `final` (the closing tail) may bring the window
            # up for the moment it takes to paste, and hand focus straight back.
            locked = self._locked_delivery(sanitized, hop=final)
            if locked is not None:
                return locked
            if not self._restore_saved_focus() and only_where_it_started:
                return False
            return system_win.type_text(sanitized)
        # Locked on and focus has moved: straight into the field over the
        # accessibility bus, or held. Focus is never moved to do it.
        locked = self._linux_locked_delivery(sanitized)
        if locked is not None:
            return locked
        if self._is_wayland():
            return self._type_wayland(sanitized)
        if shutil.which("xdotool"):
            result = subprocess.run(
                ["xdotool", "type", "--clearmodifiers", "--", sanitized],
                check=False,
                capture_output=True,
            )
            return result.returncode == 0
        return False

    def _type_wayland(self, text: str, *, prefer_wtype: bool = False) -> bool:
        if prefer_wtype and self._wtype_type(text):
            log("[PASTE] typed via wtype")
            return True
        partial = None
        scan_codes_match = self._us_layout_active()
        try:
            if scan_codes_match and type_inject.type_text(text):
                log("[PASTE] typed via app injector")
                return True
        except type_inject.PartialTypingError as error:
            partial = error
            # Complete only the unsent suffix, never duplicate the prefix.
            text = text[error.typed:]
            if not text:
                return True
        if scan_codes_match and self._ydotool_type(text):
            log("[PASTE] typed via ydotool")
            return True
        if not prefer_wtype and self._wtype_type(text):
            log("[PASTE] typed via wtype")
            return True
        log("[PASTE] direct typing failed, falling back to the clipboard")
        delivered = self.copy_to_clipboard(text) and self._send_paste_keystroke()
        if not delivered and partial is not None:
            # Live typing must stop instead of offering the prefix again.
            raise partial
        return bool(delivered)

    @staticmethod
    def _us_layout_active() -> bool:
        """Only use the US scan-code table when the compositor confirms it.

        KDE publishes the active layout over D-Bus. Other desktops use
        wtype's own keymap or the clipboard until their layout is known.
        Query every chunk: the user can switch layouts during dictation.
        """
        if not shutil.which("gdbus"):
            return False
        command = ["gdbus", "call", "--session", "--dest", "org.kde.keyboard",
                   "--object-path", "/Layouts", "--method"]
        try:
            index = subprocess.run(
                [*command, "org.kde.KeyboardLayouts.getLayout"],
                capture_output=True, text=True, timeout=0.5, check=False)
            match = re.fullmatch(r"\(uint32 (\d+),\)\s*", index.stdout)
            if index.returncode or not match:
                return False
            listed = subprocess.run(
                [*command, "org.kde.KeyboardLayouts.getLayoutsList"],
                capture_output=True, text=True, timeout=0.5, check=False)
            if listed.returncode:
                return False
            layouts = ast.literal_eval(listed.stdout)[0]
            layout = layouts[int(match[1])]
            return layout[0] == "us" and layout[1] == ""
        except (OSError, subprocess.TimeoutExpired, ValueError, SyntaxError,
                IndexError, TypeError):
            return False

    def _send_paste_keystroke(self) -> bool:
        if self._wtype_paste():
            log("[PASTE] clipboard paste keystroke sent with wtype")
            return True
        # Ctrl+V is the same chord under every keyboard layout: unlike the
        # scan-code typing path, it does not need the US-layout probe (which
        # can also fail transiently). Gating it on that probe left the whole
        # transcript on the clipboard whenever the probe was unconfirmed.
        try:
            if type_inject.paste_clipboard():
                log("[PASTE] clipboard paste keystroke sent with app injector")
                return True
        except type_inject.PartialTypingError:
            return True  # A second paste could duplicate the sent key-down.
        if self._ydotool_paste():
            log("[PASTE] clipboard paste keystroke sent with ydotool")
            return True
        return False

    def copy_to_clipboard(self, text: str) -> bool:
        """Copy text to the system clipboard.

        Public because failure reporting depends on it. It was private, and
        the daemon called the public name that did not exist - so every
        attempt to put a failure report on the clipboard raised
        AttributeError into a handler that turned it into "not copied", and
        the feature never worked once. The tests missed it by mocking the
        very attribute whose absence was the bug.

        Args:
            text: Text to copy

        Returns:
            True if successful, False otherwise

        """
        try:
            if IS_WINDOWS:
                return system_win.copy_to_clipboard(text)
            if self._is_wayland() and shutil.which("wl-copy"):
                return self._pipe_to_clipboard(["wl-copy"], text)
            if shutil.which("xclip"):
                return self._pipe_to_clipboard(
                    ["xclip", "-selection", "clipboard"], text)
            if shutil.which("xsel"):
                return self._pipe_to_clipboard(
                    ["xsel", "--clipboard", "--input"], text)
            return False
        except Exception:
            return False

    @staticmethod
    def _pipe_to_clipboard(command: list[str], text: str) -> bool:
        """Hand text to a clipboard helper without waiting on it forever.

        wl-copy and xclip both keep a process alive to serve the selection to
        whoever pastes it. They normally fork so the one launched here still
        exits, which is why the previous unbounded communicate() worked in
        practice - but it is bounded now, because this runs on the recording
        thread while reporting a failure, and that is a poor place to be
        waiting on a helper that has decided to stay in the foreground.

        A helper still running after the write is the successful case, not a
        failure. It must not be killed: for wl-copy and xclip that process
        *is* the clipboard, so killing it discards what was just copied.
        """
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            process.stdin.write(text.encode())
            process.stdin.close()
        except (BrokenPipeError, OSError):
            return False
        try:
            return process.wait(timeout=2) == 0
        except subprocess.TimeoutExpired:
            return True             # alive and holding the selection

    def get_highlighted_text(self) -> str | None:
        """Get currently highlighted/selected text.

        Returns:
            Highlighted text or None if unable to get

        """
        try:
            if self._is_wayland() and shutil.which("wl-paste"):
                result = subprocess.run(
                    ["wl-paste", "--primary"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout.strip()

            if shutil.which("xclip"):
                result = subprocess.run(
                    ["xclip", "-selection", "primary", "-o"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout.strip()

            if shutil.which("xsel"):
                result = subprocess.run(
                    ["xsel", "--primary", "--output"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0 and result.stdout.strip():
                    return result.stdout.strip()

            return None
        except Exception:
            return None

    def _is_wayland(self) -> bool:
        return self._wayland or self._xdg_session == "wayland"

    def _release_modifiers_windows(self) -> None:
        system_win.release_modifiers()

    def _release_modifiers(self) -> None:
        """Tell the compositor no modifiers are held, before injecting text.

        A backstop. The hotkey listener already tells the compositor the
        push-to-talk keys were released when the combination fires, so this
        normally has nothing to do; it covers paths that inject text without
        a hotkey being held.

        Only releases are sent, never presses, so the worst case is a
        redundant key-up.
        """
        try:
            subprocess.run(
                ["ydotool", "key", *[f"{c}:0" for c in self.MODIFIER_CODES]],
                check=False, capture_output=True, timeout=5,
            )
        except Exception:
            pass

    @staticmethod
    def _ydotool_type_timeout(text: str) -> float:
        """Seconds ydotool is allowed to spend injecting `text`.

        ydotool types keystroke-by-keystroke. A fixed 15s budget was enough
        for a short live chunk and too short for a closing multi-sentence
        tail (~500 chars timed out on KDE). Scale with length, capped so a
        stuck daemon cannot hang the recording thread forever.
        """
        # ~40ms per character plus a few seconds of fixed overhead; floor
        # keeps short strings from racing the helper's own startup.
        return max(15.0, min(120.0, 5.0 + 0.04 * len(text)))

    def _ydotool_type(self, text: str) -> bool:
        # ydotool's scan-code table cannot represent Unicode either. A zero
        # exit status for smart punctuation must not bypass wtype/clipboard.
        if not text.isascii():
            return False
        self._release_modifiers()
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(text)
            tmp = f.name
        try:
            result = subprocess.run(
                ["ydotool", "type", "--file", tmp],
                check=False,
                capture_output=True,
                timeout=self._ydotool_type_timeout(text),
            )
            if result.returncode != 0:
                log(f"[PASTE] ydotool type failed: "
                    f"{result.stderr.decode(errors='replace')}")
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            log(f"[PASTE] ydotool type timed out after "
                f"{self._ydotool_type_timeout(text):.0f}s "
                f"({len(text)} chars)")
            return False
        except Exception as e:
            log(f"[PASTE] ydotool type error: {e}")
            return False
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass
