"""Advanced hotkey management for whisper-flow with optimized key handling."""

import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from .logging import log

try:
    # X11-only fallback listener. Absent on Windows, where the native hook is
    # used, and unused on Wayland, where evdev is.
    from pynput import keyboard
except Exception:  # pragma: no cover - platform dependent
    keyboard = None


def _is_windows():
    return sys.platform == "win32"


def _is_wayland():
    """Check if running under Wayland."""
    return os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland"


def _parse_hotkey(keys_str, key_mapping):
    """Parse a hotkey string like 'cmd+alt' into a set of normalized key names."""
    parts = keys_str.lower().split("+")
    key_set = set()
    for part in parts:
        part = part.strip()
        mapped = key_mapping.get(part, part)
        key_set.add(mapped)
    return key_set


class HotkeyMode(Enum):
    """Hotkey activation modes."""

    SINGLE_PRESS = "single_press"  # Triggered once on key combination
    PUSH_TO_TALK = "push_to_talk"  # Triggered on press, released on key release


@dataclass
class HotkeyBinding:
    """Configuration for a hotkey binding."""

    keys: set[str]
    mode: HotkeyMode
    callback_press: Callable[[], None] | None = None
    callback_release: Callable[[], None] | None = None
    priority: int = 0  # Higher priority = checked first
    description: str = ""
    # The chord as the user wrote it. Order matters to the portal: a
    # modifiers-only chord is registered with its last modifier as the key,
    # so "super+alt" and "alt+super" are different key sequences, and
    # sorting the parsed set loses which one the user chose.
    raw: str = ""
    # A single-press shortcut of one or two modifiers alone: it fires on a
    # tap of them - pressed and let go with nothing else between - not as
    # they go down, where it would fire on every chord that holds them.
    tap: bool = False


# Single-press bindings of one or two modifiers would fire on every chord
# that holds them - Ctrl+Shift is held by dozens of shortcuts - so they fire
# on a tap instead (see hotkey_tap). Push-to-talk is a hold by design, and
# three-modifier chords such as the shipped ctrl+super+alt are distinctive
# enough to fire as they go down.
_MODS_ONLY = frozenset({"ctrl", "cmd", "alt", "shift"})

# A portal bind that failed once is retried on the heal path, but not on
# every ten-second heartbeat: on a compositor that asks the user each time,
# that would be a dialog every ten seconds. Five minutes is short enough
# that a portal that was merely not ready at login recovers by itself.
PORTAL_RETRY_SECONDS = 300.0


class HotkeyManager:
    """Simple, robust hotkey manager with minimal complexity."""

    def __init__(self, debounce_delay: float = 0.05):
        """Initialize the hotkey manager.

        Args:
            debounce_delay: Minimum time between key events (seconds)

        """
        self.debounce_delay = debounce_delay

        # State tracking
        self.pressed_keys: set[str] = set()
        self.active_bindings: dict[str, HotkeyBinding] = {}
        self.is_running = False
        self.keyboard_listener = None
        self._evdev_listener = None
        self._emergency_callback: Callable[[str], None] | None = None
        # start, stop and restart each replace the backend listener, and
        # they are called from three threads: the daemon's setup, its
        # watchdog and the heartbeat. The observer is fail-open, but duplicate
        # readers would still fire callbacks twice, so lifecycle replacement
        # remains serialized.
        self._lifecycle_lock = threading.RLock()

        # Simple state
        self.last_key_times: dict[str, float] = {}  # Track per-key debouncing
        self.key_press_times: dict[str, float] = {}  # Track when each key was pressed (for stuck detection)
        self.active_combination: str | None = None
        self.current_push_to_talk: str | None = None
        self.processing_callback: Callable[[], bool] | None = None

        # Heartbeat monitoring
        self.last_heartbeat = time.time()
        self.heartbeat_interval = 10.0  # 10 seconds between heartbeats
        self.heartbeat_thread = None
        # What the last heartbeat reported, so an unchanged one stays quiet.
        self._last_heartbeat_state = None
        self.stuck_key_timeout = 15.0  # Max time a key can be held before considered stuck

        # Key mapping for consistent naming (runtime keys have _l/_r suffixes)
        self.key_mapping = {
            "ctrl_l": "ctrl",
            "ctrl_r": "ctrl",
            "cmd_l": "cmd",
            "cmd_r": "cmd",
            "super_l": "cmd",
            "super_r": "cmd",
            "alt_l": "alt",
            "alt_r": "alt",
            "shift_l": "shift",
            "shift_r": "shift",
            "space": "space",
            # Shorthand names used in config
            "super": "cmd",
            "win": "cmd",
            "command": "cmd",
        }

        # Portal backend state (Wayland): preferred when usable, because the
        # compositor consumes its shortcuts and held chords never reach the
        # focused app. ``status_callback`` carries backend episodes to the
        # daemon for user notification ("pending"/"bound"/"fallback").
        self.status_callback: Callable[[str, str], None] | None = None
        self._portal_failed = False
        self._portal_retry_at = 0.0

        log("[HOTKEY] HotkeyManager initialized")

    def hotkeys_consumed(self) -> bool:
        """Whether the active backend's shortcuts are consumed upstream.

        True only for a bound portal backend: KWin intercepts its triggers,
        so the physical chord never reaches applications and injected text
        needs no modifier cleanup or Alt-menu repair. Every other backend
        observes passively and reports False.
        """
        listener = self._evdev_listener
        try:
            # Identity, not truthiness: a Mock listener answers truthy to
            # any attribute, which must never read as "consumed" and skip
            # the Alt-menu repair the observer path depends on.
            return (getattr(listener, "shortcuts_consumed", False) is True
                    and getattr(listener, "is_bound", False) is True)
        except Exception:
            return False

    def register_processing_callback(self, callback: Callable[[], bool]) -> None:
        """Register callback to check if system is processing.

        Args:
            callback: Function that returns True if system is processing

        """
        self.processing_callback = callback
        log("[HOTKEY] Processing callback registered")

    def set_emergency_callback(self, callback: Callable[[str], None]) -> None:
        """Retain the backend failure callback across listener restarts."""
        self._emergency_callback = callback
        listener = self._evdev_listener
        if listener is not None and hasattr(listener, "on_emergency"):
            listener.on_emergency = callback

    def sweep_input(self) -> int:
        """Release modifiers the compositor may hold that we do not.

        Only meaningful while idle; the daemon calls it from the watchdog
        when neither recording nor processing. Bounded inside the listener
        (rate + recency policy). Returns releases sent.
        """
        listener = self._evdev_listener
        sweep = getattr(listener, "maybe_sweep_unheld_modifiers", None)
        if sweep is None:
            sweep = getattr(listener, "sweep_unheld_modifiers", None)
        if sweep is None:
            return 0
        try:
            return sweep()
        except Exception as e:
            log(f"[HOTKEY] input sweep failed: {e}")
            return 0

    def input_status(self) -> dict:
        """Listener health snapshot for logs and diagnostics. Counts only."""
        listener = self._evdev_listener or self.keyboard_listener
        snapshot = getattr(listener, "status_snapshot", None)
        if snapshot is not None:
            try:
                return snapshot()
            except Exception as e:
                log(f"[HOTKEY] input status failed: {e}")
        return {"backend": "none", "alive": self._listener_alive()}

    def register_hotkey(
        self,
        name: str,
        keys: str,
        mode: HotkeyMode,
        callback_press: Callable[[], None] | None = None,
        callback_release: Callable[[], None] | None = None,
        priority: int = 0,
        description: str = "",
    ) -> None:
        """Register a new hotkey binding.

        Args:
            name: Unique identifier for this hotkey
            keys: Key combination string (e.g., "ctrl+cmd+alt")
            mode: Hotkey activation mode
            callback_press: Function to call when hotkey is pressed
            callback_release: Function to call when hotkey is released (push-to-talk only)
            priority: Priority for conflict resolution (higher = checked first)
            description: Human-readable description

        Returns:
            True when the binding was registered. One or two modifiers alone
            in single-press mode are registered as a tap (see hotkey_tap).

        """
        key_set = self._parse_hotkey_combination(keys)
        mods_only = bool(key_set) and key_set <= _MODS_ONLY

        # A (re)registration means the bindings may have changed, so a
        # portal bind refused earlier deserves one fresh attempt: with
        # unchanged triggers the portal rebinds silently out of its store.
        if self._portal_failed:
            current = self.active_bindings.get(name)
            if current is None or current.keys != key_set:
                log("[HOTKEY] hotkey set changed, portal gets a fresh attempt")
                self._portal_failed = False
                self._portal_retry_at = 0.0
        from .hotkey_tap import is_tap_chord
        tap = (mode == HotkeyMode.SINGLE_PRESS and mods_only
               and is_tap_chord(key_set, _MODS_ONLY))
        binding = HotkeyBinding(
            keys=key_set,
            mode=mode,
            callback_press=callback_press,
            callback_release=callback_release,
            priority=priority,
            description=description,
            raw=keys,
            tap=tap,
        )
        self.active_bindings[name] = binding
        log(
            f"[HOTKEY] Registered hotkey '{name}': {keys} ({mode.value}"
            f"{', on a tap' if tap else ''}) - keys: {key_set}",
        )
        return True

    def start(self) -> None:
        """Start the hotkey listener."""
        with self._lifecycle_lock:
            self._start_locked()

    def restart_listener(self) -> bool:
        """Replace the backend listener and report whether one is now alive.

        ``start()`` is deliberately a no-op while ``is_running`` is true,
        and that is exactly the state a dead listener leaves behind: the
        manager believes it is running while its backend thread is gone.
        The daemon's auto-heal called ``start()`` and therefore logged a
        revival that never happened, every fifteen seconds, forever. This
        is the entry point that can actually bring the listener back, both
        when it died under a running manager and when setup never managed
        to start one at all.

        Never raises: a backend that cannot start is reported as False, so
        the caller can retry on its own schedule.
        """
        with self._lifecycle_lock:
            try:
                if self.is_running:
                    self._restart_listener_locked()
                else:
                    self._start_locked()
            except Exception as e:
                log(f"[HOTKEY] Listener restart failed: {e}")
            try:
                return bool(self._listener_alive())
            except Exception:
                return False

    def _start_locked(self) -> None:
        if self.is_running:
            log("[HOTKEY] HotkeyManager is already running")
            return

        try:
            log("[HOTKEY] Starting HotkeyManager...")

            # Log registered hotkeys for debugging
            log(f"[HOTKEY] Registered hotkeys: {list(self.active_bindings.keys())}")
            for name, binding in self.active_bindings.items():
                log(f"[HOTKEY]   {name}: {binding.keys} ({binding.mode.value})")

            # One backend per platform: a low-level hook on Windows, the
            # portal-consumed global shortcuts (observer fallback) on
            # Wayland, pynput otherwise.
            if _is_windows():
                log("[HOTKEY] Windows detected, using keyboard state polling")
                self._start_windows()
            elif _is_wayland():
                self._start_wayland_locked()
            else:
                self.keyboard_listener = keyboard.Listener(
                    on_press=self._on_key_press,
                    on_release=self._on_key_release,
                )
                self.keyboard_listener.start()

            self.is_running = True
            self._start_heartbeat()
            log("[HOTKEY] HotkeyManager started successfully")
        except Exception as e:
            log(f"[HOTKEY] Failed to start HotkeyManager: {e}")
            raise

    def _listener_alive(self) -> bool:
        """Whether the active backend's listener thread is still pumping events."""
        if self._evdev_listener:
            return self._evdev_listener.is_alive()
        if self.keyboard_listener:
            return self.keyboard_listener.is_alive()
        return False

    def is_alive(self) -> bool:
        """Whether the backend listener is up and pumping.

        The daemon watchdog polls this to revive a dead listener. It used
        to probe hasattr() for a method that did not exist, so the whole
        auto-heal block never ran and a listener that failed at startup -
        grabbed keyboards elsewhere, no permission - stayed dead, tray-only,
        until someone restarted the app by hand.
        """
        try:
            return self._listener_alive()
        except Exception:
            return False

    def _listener_pump_age(self) -> float | None:
        """Seconds since the backend last pumped events, if it reports one."""
        listener = self._evdev_listener
        pump_age = getattr(listener, "pump_age_seconds", None)
        if pump_age is None:
            return None
        try:
            return pump_age()
        except Exception as e:
            log(f"[HOTKEY] pump age check failed: {e}")
            return None

    def _start_windows(self):
        """Start the Windows low-level keyboard hook."""
        from .hotkey_win import WinHotkeyListener

        listener = WinHotkeyListener()
        listener.escape_callback = self._handle_escape_key
        if self._emergency_callback is not None and hasattr(
                listener, "on_emergency"):
            listener.on_emergency = self._emergency_callback
        for name, binding in self.active_bindings.items():
            key_str = "+".join(sorted(binding.keys))
            release_cb = (binding.callback_release
                          if binding.mode == HotkeyMode.PUSH_TO_TALK else None)
            listener.register_hotkey(
                name, key_str, binding.callback_press, release_cb,
                tap=binding.tap,
            )
        self._install_listener(listener)
        log("[HOTKEY] Windows hotkey listener started")

    def _install_listener(self, listener) -> None:
        """Start a new backend listener, and only then make it the current one.

        A listener that fails to start is never installed, so it cannot
        displace one that works; whatever was current before is stopped first,
        so no orphan observer can fire duplicate callbacks.
        """
        previous = self._evdev_listener
        if previous is not None and previous is not listener:
            self._evdev_listener = None
            try:
                previous.stop()
            except Exception as e:
                log(f"[HOTKEY] Error stopping previous listener: {e}")
        listener.start()
        self._evdev_listener = listener

    def _start_evdev(self):
        """Observe Wayland hotkeys without grabbing or proxying keyboards."""
        from .hotkey_evdev_observer import EvdevHotkeyObserver

        listener = EvdevHotkeyObserver()
        listener.escape_callback = self._handle_escape_key
        if self._emergency_callback is not None:
            listener.on_emergency = self._emergency_callback

        for name, binding in self.active_bindings.items():
            # Build key string from the parsed set (which is normalized)
            key_str = "+".join(sorted(binding.keys))
            press_cb = binding.callback_press
            release_cb = binding.callback_release if binding.mode == HotkeyMode.PUSH_TO_TALK else None

            # Observer mode never withholds or synthesises a physical event.
            # The argument stays false explicitly: turning it on must never
            # silently recreate the old exclusive proxy architecture.
            listener.register_hotkey(
                name, key_str, press_cb, release_cb,
                release_modifiers=False, tap=binding.tap,
            )

        self._install_listener(listener)
        log("[HOTKEY] Fail-open evdev hotkey observer started")

    def _start_wayland_locked(self) -> None:
        """Pick the Wayland backend: portal when usable, observer otherwise.

        The portal's shortcuts are consumed by the compositor, so a held
        chord never reaches the focused app and live words stream cleanly.
        The observer never consumes anything, so holding its chord turns
        injected text into shortcuts and live mode stays off there.
        """
        if self._portal_failed and time.monotonic() >= self._portal_retry_at:
            log("[HOTKEY] retrying the portal backend after an earlier "
                "failure")
            self._portal_failed = False
        if not self._portal_failed:
            try:
                self._start_portal()
                return
            except Exception as exc:
                log(f"[HOTKEY] portal backend unavailable ({exc}), "
                    "falling back to the fail-open observer")
                # A synchronous failure (no Gio, no portal service) must
                # not be retried on every heartbeat either; the heal path
                # is the place that retries, on the same five-minute clock.
                self._portal_failed = True
                self._portal_retry_at = (
                    time.monotonic() + PORTAL_RETRY_SECONDS)
        else:
            log("[HOTKEY] portal previously failed, using fail-open observer")
        try:
            self._start_evdev()
        except Exception as exc:
            # The observer needs a readable keyboard device. A remote
            # desktop session, an unplugged USB keyboard or a dropped
            # Bluetooth link leaves none, and then the portal was the only
            # backend that could have worked. Say so instead of leaving a
            # manager that looks alive with no listener behind it.
            log(f"[HOTKEY] fail-open observer unavailable ({exc})")
            self._report_backend_status("unavailable", str(exc))
            raise
        self._report_backend_status("fallback", "portal unavailable")

    def _start_portal(self) -> None:
        """Bind Wayland hotkeys as compositor-consumed global shortcuts."""
        from .hotkey_portal import PortalHotkeyListener

        listener = PortalHotkeyListener(
            on_bind_complete=self._on_portal_bind_complete)
        listener.escape_callback = self._handle_escape_key
        if self._emergency_callback is not None and hasattr(
                listener, "on_emergency"):
            listener.on_emergency = self._emergency_callback
        for name, binding in self.active_bindings.items():
            # The raw chord, not the sorted key set: the portal turns the
            # last modifier of a modifiers-only chord into the key, so the
            # order the user wrote is part of the binding.
            key_str = binding.raw or "+".join(sorted(binding.keys))
            release_cb = (binding.callback_release
                          if binding.mode == HotkeyMode.PUSH_TO_TALK else None)
            listener.register_hotkey(
                name, key_str, binding.callback_press, release_cb,
                release_modifiers=False,
            )
        self._install_listener(listener)
        log("[HOTKEY] Portal global-shortcut backend started "
            "(binding in progress)")

    def _report_backend_status(self, state: str, detail: str) -> None:
        callback = self.status_callback
        if callback is None:
            return
        try:
            callback(state, detail)
        except Exception as e:
            log(f"[HOTKEY] backend status callback failed: {e}")

    def _on_portal_bind_complete(self, ok: bool | None, detail: str) -> None:
        """Route the portal bind outcome (runs on the portal worker thread)."""
        with self._lifecycle_lock:
            if ok is None:
                log(f"[HOTKEY] portal bind pending: {detail}")
                self._report_backend_status("pending", detail)
                return
            if ok:
                log(f"[HOTKEY] portal bind complete: {detail}")
                self._report_backend_status("bound", detail)
                return
            log(f"[HOTKEY] portal bind failed: {detail}")
            self._fallback_to_observer_locked(detail)

    def _fallback_to_observer(self, reason: str) -> None:
        """Swap a failed portal backend for the observer, exactly once."""
        with self._lifecycle_lock:
            self._fallback_to_observer_locked(reason)

    def _fallback_to_observer_locked(self, reason: str) -> None:
        if self._portal_failed:
            return
        listener = self._evdev_listener
        if listener is None or (
                getattr(listener, "backend_name", None) != "portal"):
            return
        self._portal_failed = True
        self._portal_retry_at = time.monotonic() + PORTAL_RETRY_SECONDS
        log(f"[HOTKEY] falling back to the fail-open observer ({reason})")
        try:
            self._evdev_listener = None
            listener.stop()
        except Exception as e:
            log(f"[HOTKEY] Error stopping failed portal backend: {e}")
        try:
            self._start_evdev()
        except Exception as e:
            log(f"[HOTKEY] observer fallback failed: {e}")
        self._report_backend_status("fallback", reason)

    def _portal_needs_fallback(self) -> bool:
        listener = self._evdev_listener
        return bool(
            listener is not None
            and getattr(listener, "backend_name", None) == "portal"
            and getattr(listener, "bind_failed", False)
            and not self._portal_failed)

    def stop(self) -> None:
        """Stop the hotkey listener."""
        with self._lifecycle_lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if not self.is_running:
            return

        try:
            log("[HOTKEY] Stopping HotkeyManager...")
            # Stop evdev listener if active
            if hasattr(self, "_evdev_listener") and self._evdev_listener:
                self._evdev_listener.stop()
                self._evdev_listener = None
            if self.keyboard_listener:
                self.keyboard_listener.stop()
                self.keyboard_listener = None
            self.is_running = False

            # Reset state
            self.pressed_keys.clear()
            self.last_key_times.clear()
            self.key_press_times.clear()
            self.active_combination = None
            self.current_push_to_talk = None

            log("[HOTKEY] HotkeyManager stopped")
        except Exception as e:
            log(f"[HOTKEY] Error stopping HotkeyManager: {e}")

    def _parse_hotkey_combination(self, hotkey_str: str) -> set[str]:
        """Parse hotkey string into a set of key names.

        Args:
            hotkey_str: Hotkey combination string (e.g., "ctrl+cmd+alt")

        Returns:
            Set of standardized key names

        """
        parts = hotkey_str.lower().split("+")
        key_set = set()

        for part in parts:
            part = part.strip()
            # Apply key mapping so config names match runtime pressed keys
            mapped = self.key_mapping.get(part, part)
            key_set.add(mapped)

        return key_set

    def _get_key_name(self, key) -> str:
        """Get standardized key name from pynput key object.

        Args:
            key: Pynput key object

        Returns:
            Standardized key name string

        """
        try:
            # Validate that this is a proper key object
            if key is None:
                log("[HOTKEY] Received None key object")
                return None

            # Log the raw key object for debugging
            log(f"[HOTKEY] Raw key object: {key} (type: {type(key)})")

            if hasattr(key, "name"):
                key_name = key.name.lower()
                log(f"[HOTKEY] Key has name attribute: {key_name}")
            elif hasattr(key, "char") and key.char:
                key_name = key.char.lower()
                log(f"[HOTKEY] Key has char attribute: {key_name}")
            elif hasattr(key, "vk"):
                # Virtual key code
                vk = key.vk
                log(f"[HOTKEY] Key has vk attribute: {vk}")
                # Map common virtual key codes
                vk_mapping = {
                    16: "shift",  # VK_SHIFT
                    17: "ctrl",  # VK_CONTROL
                    18: "alt",  # VK_MENU
                    91: "cmd",  # VK_LWIN
                    92: "cmd",  # VK_RWIN
                }
                key_name = vk_mapping.get(vk, f"vk_{vk}")
                log(f"[HOTKEY] Mapped vk {vk} to {key_name}")
            else:
                # Not a valid key object
                log(
                    f"[HOTKEY] Invalid key object: {key} - no name, char, or vk attributes",
                )
                return None

            # Validate key name - reject empty or invalid names
            if not key_name or key_name.strip() == "":
                log(f"[HOTKEY] Empty key name from object: {key}")
                return None

            # Apply key mapping for consistency
            mapped_name = self.key_mapping.get(key_name, key_name)
            log(f"[HOTKEY] Final mapped key name: {key_name} -> {mapped_name}")
            return mapped_name
        except Exception as e:
            log(f"[HOTKEY] Error in _get_key_name: {e}")
            return None

    def _on_key_press(self, key) -> None:
        """Handle key press events with robust error handling.

        Args:
            key: Pynput key object

        """
        try:
            current_time = time.time()
            key_name = self._get_key_name(key)

            # Validate key name - ignore invalid keys
            if key_name is None:
                log(f"[HOTKEY] Ignoring invalid key: {key}")
                return

            log(f"[HOTKEY] Key PRESS: {key_name}")

            # Escape first, before the processing gate: it is the cancel key,
            # so it has to work precisely while a recording is running - which
            # is exactly when the gate below drops everything else. Behind the
            # gate it was unreachable, and a recording could never be cancelled.
            if key_name in ["esc", "escape"]:
                log("[HOTKEY] Escape key detected")
                self._handle_escape_key()
                return

            # Check if system is processing - ignore keys if so
            if self.processing_callback:
                is_processing = self.processing_callback()
                if is_processing:
                    log(f"[HOTKEY] Ignoring key {key_name} - system is processing")
                    return

            # Check if this key is part of any registered hotkey combination
            is_hotkey_key = False
            matching_hotkeys = []
            for binding in self.active_bindings.values():
                if key_name in binding.keys:
                    is_hotkey_key = True
                    matching_hotkeys.append(list(binding.keys))
                    break

            if not is_hotkey_key:
                log(
                    f"[HOTKEY] Ignoring key {key_name} - not part of any hotkey combination",
                )
                return

            log(
                f"[HOTKEY] Key {key_name} is part of hotkey combinations: {matching_hotkeys}",
            )

            # Per-key debouncing (only debounce repeated presses of the SAME key)
            if key_name in self.last_key_times:
                time_since_last = current_time - self.last_key_times[key_name]
                if time_since_last < self.debounce_delay:
                    log(
                        f"[HOTKEY] Debouncing key {key_name} (last press was {time_since_last:.3f}s ago)",
                    )
                    return

            # Don't trigger new combinations while one is active
            if self.active_combination is not None:
                log(
                    f"[HOTKEY] Ignoring {key_name} - combination {self.active_combination} is already active",
                )
                return

            # Log before adding to pressed_keys
            log(
                f"[HOTKEY] Adding {key_name} to pressed_keys. Before: {self.pressed_keys}",
            )
            self.pressed_keys.add(key_name)
            self.key_press_times[key_name] = current_time
            log(f"[HOTKEY] After adding {key_name}: {self.pressed_keys}")

            # Check for hotkey matches
            self._check_hotkey_combinations()

            # Update per-key timing
            self.last_key_times[key_name] = current_time

        except Exception as e:
            log(f"[HOTKEY] Error in key press handler: {e}")
            # Reset to known good state
            self.pressed_keys.clear()
            self.key_press_times.clear()
            self.active_combination = None

    def _on_key_release(self, key) -> None:
        """Handle key release events with robust error handling.

        Args:
            key: Pynput key object

        """
        try:
            key_name = self._get_key_name(key)

            # Validate key name - ignore invalid keys
            if key_name is None:
                return

            log(f"[HOTKEY] Key RELEASE: {key_name}")

            # Only process release if the key is actually in pressed_keys
            if key_name not in self.pressed_keys:
                log(f"[HOTKEY] Ignoring release of {key_name} - not in pressed_keys")
                return

            # Log before removing from pressed_keys
            log(
                f"[HOTKEY] Removing {key_name} from pressed_keys. Before: {self.pressed_keys}",
            )
            self.pressed_keys.discard(key_name)
            self.key_press_times.pop(key_name, None)
            log(f"[HOTKEY] After removing {key_name}: {self.pressed_keys}")

            # Handle push-to-talk release - only when ALL keys in the combination are released
            if self.current_push_to_talk:
                binding = self.active_bindings[self.current_push_to_talk]
                # Check if ANY key from the combination is still pressed
                still_pressed = any(key in self.pressed_keys for key in binding.keys)
                if not still_pressed:
                    log(
                        f"[HOTKEY] Releasing push-to-talk hotkey: {self.current_push_to_talk}",
                    )
                    self._trigger_hotkey_release(self.current_push_to_talk)
                    self.current_push_to_talk = None
                else:
                    log(
                        f"[HOTKEY] Push-to-talk {self.current_push_to_talk} still active - keys still pressed: {[k for k in binding.keys if k in self.pressed_keys]}",
                    )

            # Reset combination state when all keys released
            if len(self.pressed_keys) == 0:
                if self.active_combination:
                    log(
                        f"[HOTKEY] All keys released, clearing active combination: {self.active_combination}",
                    )
                self.active_combination = None

        except Exception as e:
            log(f"[HOTKEY] Error in key release handler: {e}")
            # Reset to known good state
            self.pressed_keys.clear()
            self.key_press_times.clear()
            self.active_combination = None
            self.current_push_to_talk = None

    def _check_hotkey_combinations(self) -> None:
        """Check for complete hotkey combinations and trigger callbacks."""
        try:
            # Find all matching combinations
            matching_bindings = []
            for name, binding in self.active_bindings.items():
                # A tap needs to see every key, and this backend is only
                # told about the shortcuts' own: not run here.
                if binding.tap:
                    continue
                if binding.keys.issubset(self.pressed_keys):
                    matching_bindings.append((name, binding))
                    log(
                        f"[HOTKEY] Found matching hotkey: {name} with keys {binding.keys}",
                    )

            if not matching_bindings:
                log(
                    f"[HOTKEY] No matching hotkeys for pressed keys: {self.pressed_keys}",
                )
                # Clear active combination if no matches found
                if self.active_combination:
                    log(
                        f"[HOTKEY] Clearing active combination {self.active_combination} - no matches found",
                    )
                    self.active_combination = None
                    self.current_push_to_talk = None
                return

            # Sort by most specific first (most keys), then by priority
            sorted_bindings = sorted(
                matching_bindings,
                key=lambda x: (len(x[1].keys), x[1].priority),
                reverse=True,
            )

            # Trigger the most specific matching combination
            name, binding = sorted_bindings[0]

            # Only set active combination if we're not already in that state
            if self.active_combination != name:
                log(f"[HOTKEY] Activating hotkey: {name} (mode: {binding.mode.value})")
                self.active_combination = name

                if binding.mode == HotkeyMode.PUSH_TO_TALK:
                    self.current_push_to_talk = name
                    log(f"[HOTKEY] Set current push-to-talk: {name}")

                self._trigger_hotkey_press(name)
            else:
                log(f"[HOTKEY] Hotkey {name} already active, not re-triggering")

        except Exception as e:
            log(f"[HOTKEY] Error in hotkey combination check: {e}")
            # Reset to known good state
            self.active_combination = None
            self.current_push_to_talk = None

    def _trigger_hotkey_press(self, name: str) -> None:
        """Trigger hotkey press callback.

        Args:
            name: Name of hotkey to trigger

        """
        try:
            binding = self.active_bindings[name]
            log(f"[HOTKEY] Triggering press callback for: {name}")
            if binding.callback_press:
                binding.callback_press()
                log(f"[HOTKEY] Press callback completed for: {name}")
            else:
                log(f"[HOTKEY] No press callback registered for: {name}")
        except Exception as e:
            log(f"[HOTKEY] Error triggering hotkey press '{name}': {e}")

    def _trigger_hotkey_release(self, name: str) -> None:
        """Trigger hotkey release callback.

        Args:
            name: Name of hotkey to trigger

        """
        try:
            binding = self.active_bindings[name]
            log(f"[HOTKEY] Triggering release callback for: {name}")
            if binding.callback_release:
                binding.callback_release()
                log(f"[HOTKEY] Release callback completed for: {name}")
            else:
                log(f"[HOTKEY] No release callback registered for: {name}")
        except Exception as e:
            log(f"[HOTKEY] Error triggering hotkey release '{name}': {e}")

    def force_reset(self) -> None:
        """Force reset all hotkey state. Call this when recording stops to prevent stuck keys."""
        log(
            f"[HOTKEY] Force reset - clearing state. pressed_keys was: {self.pressed_keys}, active: {self.active_combination}, ptt: {self.current_push_to_talk}",
        )
        self.pressed_keys.clear()
        self.key_press_times.clear()
        self.last_key_times.clear()
        self.active_combination = None
        self.current_push_to_talk = None

    def _handle_escape_key(self) -> None:
        """Handle escape key press for canceling operations."""
        # This can be overridden or configured with a callback
        log("[HOTKEY] Escape key pressed - calling escape handler")

    def _start_heartbeat(self):
        """Start heartbeat monitoring thread."""
        if self.heartbeat_thread and self.heartbeat_thread.is_alive():
            return

        self.heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop,
            daemon=True,
            name="HotkeyManager-Heartbeat",
        )
        self.heartbeat_thread.start()
        log("[HOTKEY] HotkeyManager heartbeat started")

    def _heartbeat_loop(self):
        """Heartbeat loop to monitor hotkey manager health."""
        while self.is_running:
            try:
                self._heartbeat_check()
            except Exception as e:
                log(f"[HOTKEY] Heartbeat error: {e}")

            time.sleep(self.heartbeat_interval)

    def _heartbeat_check(self) -> None:
        """One heartbeat pass: timestamps, stuck keys, listener liveness."""
        current_time = time.time()

        # Update heartbeat timestamp
        self.last_heartbeat = current_time

        # Only when it changes, exactly as the daemon's watchdog does.
        #
        # An idle heartbeat every ten seconds against a 300-line ring
        # buffer meant the log held the last fifty minutes of "nothing
        # happened" and nothing else. A log sent in to explain a
        # problem arrived as 300 identical lines with every event that
        # mattered already pushed out of the far end - which is not a
        # diagnostic, it is proof the app was running.
        state = (self.is_running, self._listener_alive(),
                 len(self.pressed_keys), self.active_combination,
                 self.current_push_to_talk)
        if state != self._last_heartbeat_state:
            self._last_heartbeat_state = state
            log(
                f"[HOTKEY] Heartbeat - running: {self.is_running}, listener_alive: {self._listener_alive()}, pressed_keys: {len(self.pressed_keys)}, active_combination: {self.active_combination}, push_to_talk: {self.current_push_to_talk}",
            )

        # Safety check: if we have an active combination but no pressed keys, clear it
        if self.active_combination and not self.pressed_keys:
            log(
                f"[HOTKEY] Safety check: clearing active combination {self.active_combination} - no keys pressed",
            )
            self.active_combination = None
            self.current_push_to_talk = None

        # Stuck key detection: remove keys held longer than the timeout
        self._evict_stuck_keys(current_time)

        # Check for inconsistent state: active_combination set but not all combo keys are pressed
        if self.active_combination and self.pressed_keys:
            binding = self.active_bindings.get(self.active_combination)
            if binding and not binding.keys.issubset(self.pressed_keys):
                log(
                    f"[HOTKEY] Inconsistent state: active combination {self.active_combination} keys {binding.keys} not all in pressed_keys {self.pressed_keys}",
                )
                # Only reset if the missing keys aren't coming back (they were released)
                # If released keys are missing, this means we missed release events
                log(
                    "[HOTKEY] Resetting active state due to inconsistent key state",
                )
                self.active_combination = None
                self.current_push_to_talk = None

        # Check if the keyboard listener is still alive
        if self._portal_needs_fallback():
            log("[HOTKEY] Portal bind failed, falling back to observer")
            self._fallback_to_observer("bind failed")
            return
        if not self._listener_alive():
            log("[HOTKEY] Warning: Keyboard listener died, attempting restart")
            self._restart_listener()
        else:
            # A wedged reader thread is still "alive" - the pump
            # stamp is what proves it is turning. The listener's own
            # supervisor is the fast path (1s); this is the backup.
            age = self._listener_pump_age()
            if age is not None and age > 30.0:
                log(f"[HOTKEY] Warning: listener pump stale "
                    f"({age:.0f}s), attempting restart")
                self._restart_listener()

    def _evict_stuck_keys(self, current_time: float) -> None:
        """Drop keys that have looked held for longer than the stuck timeout.

        Not while a push-to-talk combination is active. Holding the hotkey
        for a whole sentence is the normal case, and it crosses the timeout
        at fifteen seconds; evicting those keys then lost the release that
        ends the recording, so letting go did nothing and the microphone ran
        on to the maximum-duration watchdog. A genuinely stuck release while
        recording is still bounded by that same watchdog.
        """
        if self.current_push_to_talk:
            return

        stuck_keys = []
        for key_name, press_time in list(self.key_press_times.items()):
            held_duration = current_time - press_time
            if held_duration > self.stuck_key_timeout:
                stuck_keys.append((key_name, held_duration))

        if stuck_keys:
            log(
                f"[HOTKEY] Stuck key detection: keys held too long: {[(k, f'{d:.1f}s') for k, d in stuck_keys]}",
            )
            for key_name, _ in stuck_keys:
                self.pressed_keys.discard(key_name)
                self.key_press_times.pop(key_name, None)
                self.last_key_times.pop(key_name, None)
            log(
                f"[HOTKEY] Stuck keys removed. pressed_keys now: {self.pressed_keys}",
            )
            # If pressed_keys is now empty, clear the active state
            if not self.pressed_keys:
                log(
                    "[HOTKEY] Stuck key recovery: all keys cleared, resetting active state",
                )
                self.active_combination = None
                self.current_push_to_talk = None

    def _restart_listener(self):
        """Restart the keyboard listener if it died, using the same backend."""
        with self._lifecycle_lock:
            if not self.is_running:
                return              # stopped meanwhile: nothing to restart
            self._restart_listener_locked()

    def _restart_listener_locked(self):
        try:
            log("[HOTKEY] Restarting keyboard listener...")
            # Stop existing listener
            if self._evdev_listener:
                try:
                    self._evdev_listener.stop()
                except Exception as e:
                    log(f"[HOTKEY] Error stopping dead evdev listener: {e}")
                self._evdev_listener = None
            if self.keyboard_listener:
                self.keyboard_listener.stop()
                self.keyboard_listener = None

            # Reset state
            self.pressed_keys.clear()
            self.last_key_times.clear()
            self.key_press_times.clear()
            self.active_combination = None
            self.current_push_to_talk = None

            # Start a new listener on whichever backend this session uses
            if _is_windows():
                self._start_windows()
            elif _is_wayland():
                self._start_wayland_locked()
            else:
                self.keyboard_listener = keyboard.Listener(
                    on_press=self._on_key_press,
                    on_release=self._on_key_release,
                )
                self.keyboard_listener.start()
            # "Started" is not "working": the observer raises when no
            # keyboard can be read, and the portal can still fail its bind.
            # Claim success only for a listener that is actually up, so the
            # log matches what the user experiences.
            if self._listener_alive():
                log("[HOTKEY] Keyboard listener restarted")
            else:
                log("[HOTKEY] Keyboard listener restart left no live backend")

        except Exception as e:
            log(f"[HOTKEY] Failed to restart keyboard listener: {e}")

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
