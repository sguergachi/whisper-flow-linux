"""Unit tests for the HotkeyManager class."""

import time
from unittest.mock import Mock, patch

import pytest

from whisper_flow.hotkey_manager import HotkeyManager, HotkeyMode
from whisper_flow.hotkey_manager import keyboard as _keyboard

# pynput is a Linux/X11 dependency here; on Windows the import
# leaves it as None, so tests that patch keyboard.Listener have
# nothing to patch and must not pretend to cover anything.
needs_pynput = pytest.mark.skipif(
    _keyboard is None, reason="pynput is not available on this platform")


class TestHotkeyManager:
    """Test the HotkeyManager class."""

    def test_init(self):
        """Test default initialization."""
        manager = HotkeyManager()
        assert manager.debounce_delay == 0.05
        assert manager.pressed_keys == set()
        assert manager.active_bindings == {}
        assert manager.is_running is False
        assert manager.keyboard_listener is None
        assert manager.active_combination is None
        assert manager.current_push_to_talk is None
        assert manager.processing_callback is None

    def test_init_with_custom_values(self):
        """Test initialization with custom values."""
        manager = HotkeyManager(debounce_delay=0.1)
        assert manager.debounce_delay == 0.1
        assert manager.pressed_keys == set()
        assert manager.active_bindings == {}
        assert manager.is_running is False

    def test_register_hotkey(self):
        """Test registering hotkeys."""
        manager = HotkeyManager()
        callback = Mock()

        manager.register_hotkey(
            name="test_hotkey",
            keys="ctrl+cmd+space",
            mode=HotkeyMode.SINGLE_PRESS,
            callback_press=callback,
            priority=1,
            description="Test hotkey",
        )

        assert "test_hotkey" in manager.active_bindings
        binding = manager.active_bindings["test_hotkey"]
        assert binding.keys == {"ctrl", "cmd", "space"}
        assert binding.mode == HotkeyMode.SINGLE_PRESS
        assert binding.callback_press == callback
        assert binding.priority == 1
        assert binding.description == "Test hotkey"

    def test_a_single_press_of_modifiers_alone_is_a_tap(self):
        """Win alone, or Ctrl+Shift, fires on a tap - not refused, and not
        fired going down, where it would fire on every chord holding it."""
        manager = HotkeyManager()
        for name, keys in (("win", "super"), ("pair", "ctrl+shift")):
            assert manager.register_hotkey(
                name, keys, HotkeyMode.SINGLE_PRESS, callback_press=Mock(),
            ) is True
            assert manager.active_bindings[name].tap is True
        manager.register_hotkey("ptt", "super", HotkeyMode.PUSH_TO_TALK,
                                callback_press=Mock())
        manager.register_hotkey("three", "ctrl+super+alt",
                                HotkeyMode.SINGLE_PRESS, callback_press=Mock())
        assert manager.active_bindings["ptt"].tap is False
        assert manager.active_bindings["three"].tap is False

    def test_the_key_state_backend_never_fires_a_tap_going_down(self):
        """pynput is told only the shortcuts' own keys, so it cannot tell
        Win from Win+E: a tap shortcut does not run there."""
        manager = HotkeyManager()
        fired = Mock()
        manager.register_hotkey("win", "super", HotkeyMode.SINGLE_PRESS,
                                callback_press=fired)
        manager.pressed_keys = {"cmd"}
        manager._check_hotkey_combinations()
        fired.assert_not_called()

    def test_the_windows_listener_is_told_which_shortcut_is_a_tap(
            self, monkeypatch):
        manager = HotkeyManager()
        manager.register_hotkey("win", "super", HotkeyMode.SINGLE_PRESS,
                                callback_press=Mock())
        manager.register_hotkey("ptt", "super+alt", HotkeyMode.PUSH_TO_TALK,
                                callback_press=Mock(), callback_release=Mock())
        listener = Mock()
        import whisper_flow.hotkey_win as hotkey_win_module
        monkeypatch.setattr(hotkey_win_module, "WinHotkeyListener",
                            lambda: listener, raising=False)
        monkeypatch.setattr(manager, "_install_listener", lambda lst: None)
        manager._start_windows()
        taps = {c.args[0]: c.kwargs.get("tap")
                for c in listener.register_hotkey.call_args_list}
        assert taps == {"win": True, "ptt": False}

    def test_register_hotkey_keeps_push_to_talk_and_three_modifier_chords(self):
        """super+alt push-to-talk and the shipped ctrl+super+alt command
        hotkey are modifiers-only by design and must still register."""
        manager = HotkeyManager()
        assert manager.register_hotkey(
            "ptt", "super+alt", HotkeyMode.PUSH_TO_TALK,
            callback_press=Mock(),
        ) is True
        assert manager.register_hotkey(
            "cmd", "ctrl+super+alt", HotkeyMode.SINGLE_PRESS,
            callback_press=Mock(),
        ) is True
        assert {"ptt", "cmd"} <= set(manager.active_bindings)

    def test_parse_hotkey_combination(self):
        """Test parsing hotkey combinations."""
        manager = HotkeyManager()

        # Test simple combination
        keys = manager._parse_hotkey_combination("ctrl+cmd")
        assert keys == {"ctrl", "cmd"}

        # Test complex combination
        keys = manager._parse_hotkey_combination("ctrl+cmd+alt+space")
        assert keys == {"ctrl", "cmd", "alt", "space"}

        # Test single key
        keys = manager._parse_hotkey_combination("a")
        assert keys == {"a"}

    def test_get_key_name(self):
        """Test key name standardization."""
        manager = HotkeyManager()

        # Test key with name attribute
        mock_key = Mock()
        mock_key.name = "ctrl_l"
        assert manager._get_key_name(mock_key) == "ctrl"

        # Test basic key mapping functionality
        assert manager.key_mapping.get("ctrl_l", "ctrl_l") == "ctrl"
        assert manager.key_mapping.get("cmd_r", "cmd_r") == "cmd"

    @needs_pynput
    @patch("whisper_flow.hotkey_manager._is_wayland", return_value=False)
    @patch("whisper_flow.hotkey_manager._is_windows", return_value=False)
    @patch("whisper_flow.hotkey_manager.keyboard.Listener")
    def test_start_stop(self, mock_listener_class, _mock_win, _mock_wayland):
        """Starting and stopping the manager on the X11 backend.

        The backend is pinned: left to itself this picks evdev on Wayland and
        grabs the machine's real keyboards, which a test must never do.
        """
        mock_listener = Mock()
        mock_listener_class.return_value = mock_listener

        manager = HotkeyManager()

        # Test start
        manager.start()
        assert manager.is_running is True
        assert manager.keyboard_listener == mock_listener
        mock_listener_class.assert_called_once()
        mock_listener.start.assert_called_once()

        # Test stop
        manager.stop()
        assert manager.is_running is False
        assert manager.keyboard_listener is None
        mock_listener.stop.assert_called_once()
        assert len(manager.pressed_keys) == 0
        assert manager.active_combination is None
        assert manager.current_push_to_talk is None

    @needs_pynput
    def test_start_already_running(self):
        """Test starting when already running."""
        manager = HotkeyManager()
        manager.is_running = True

        with patch(
            "whisper_flow.hotkey_manager.keyboard.Listener",
        ) as mock_listener_class:
            manager.start()
            mock_listener_class.assert_not_called()

    def test_stop_not_running(self):
        """Test stopping when not running."""
        manager = HotkeyManager()
        manager.is_running = False
        manager.keyboard_listener = None

        # Should not raise any exceptions
        manager.stop()
        assert manager.is_running is False

    @patch("whisper_flow.hotkey_manager.time.time")
    def test_on_key_press_debouncing(self, mock_time):
        """Per-key debouncing ignores a repeat within the debounce window.

        Both keys have to belong to a registered binding: the manager only
        tracks keys that are part of some hotkey, and ignores the rest so
        ordinary typing does not accumulate state.
        """
        manager = HotkeyManager()
        manager.register_hotkey("pair", "a+b", HotkeyMode.PUSH_TO_TALK)
        manager.last_key_times["a"] = 100.0
        mock_time.return_value = 100.02  # inside the debounce window for "a"

        mock_key = Mock()
        mock_key.name = "a"

        # A repeat of "a" this soon is dropped.
        manager._on_key_press(mock_key)
        assert "a" not in manager.pressed_keys

        # A different key has its own window, so it is not debounced.
        mock_key.name = "b"
        manager._on_key_press(mock_key)
        assert "b" in manager.pressed_keys

    def test_key_mapping(self):
        """Test key mapping for different key variations."""
        manager = HotkeyManager()

        # Test left/right ctrl mapping
        mock_key = Mock()
        mock_key.name = "ctrl_l"
        assert manager._get_key_name(mock_key) == "ctrl"

        mock_key.name = "ctrl_r"
        assert manager._get_key_name(mock_key) == "ctrl"

        # Test left/right cmd mapping
        mock_key.name = "cmd_l"
        assert manager._get_key_name(mock_key) == "cmd"

        mock_key.name = "cmd_r"
        assert manager._get_key_name(mock_key) == "cmd"

    def test_processing_callback(self):
        """Test processing callback functionality."""
        manager = HotkeyManager()

        # Test without callback
        assert manager.processing_callback is None

        # Register callback
        callback_called = False

        def test_callback():
            nonlocal callback_called
            callback_called = True
            return True

        manager.register_processing_callback(test_callback)
        assert manager.processing_callback == test_callback

        # Test callback is called
        assert manager.processing_callback() == True
        assert callback_called == True

    def test_ignore_keys_when_processing(self):
        """Test that keys are ignored when system is processing."""
        manager = HotkeyManager()

        # Register a processing callback that returns True
        manager.register_processing_callback(lambda: True)

        # Register a test hotkey
        callback_called = False

        def test_callback():
            nonlocal callback_called
            callback_called = True

        manager.register_hotkey(
            "test",
            "ctrl+cmd+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=test_callback,
        )

        # Simulate key press when processing - should be ignored
        class MockKey:
            def __init__(self, name):
                self.name = name

        # This should not trigger the callback because processing callback returns True
        manager._on_key_press(MockKey("ctrl"))
        manager._on_key_press(MockKey("cmd"))
        manager._on_key_press(MockKey("space"))

        # Callback should not be called because system is processing
        assert not callback_called
        assert manager.active_combination is None

        # Now test without processing callback - should work normally
        manager.register_processing_callback(lambda: False)
        manager.pressed_keys.clear()
        manager._on_key_press(MockKey("ctrl"))
        manager._on_key_press(MockKey("cmd"))
        manager._on_key_press(MockKey("space"))

        # Now callback should be called
        assert callback_called
        assert manager.active_combination == "test"

    def test_robust_error_handling(self):
        """Test that errors in key handling are handled gracefully."""
        manager = HotkeyManager()

        # Register a hotkey with a callback that raises an exception
        def bad_callback():
            raise Exception("Test error")

        manager.register_hotkey(
            "test",
            "ctrl+cmd+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=bad_callback,
        )

        # This should not crash even though callback raises an exception
        manager.pressed_keys = {"ctrl", "cmd", "space"}
        manager._check_hotkey_combinations()

        # The combination should still be set even if callback fails
        assert manager.active_combination == "test"

        # Test that the system continues to work after callback error
        manager.pressed_keys.clear()
        manager.active_combination = None

        # Register a working hotkey with different keys
        callback_called = False

        def good_callback():
            nonlocal callback_called
            callback_called = True

        manager.register_hotkey(
            "good",
            "ctrl+alt+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=good_callback,
        )

        # This should work normally
        manager.pressed_keys = {"ctrl", "alt", "space"}
        manager._check_hotkey_combinations()

        assert callback_called
        assert manager.active_combination == "good"

    def test_invalid_key_input_handling(self):
        """Test that invalid key inputs don't corrupt state."""
        manager = HotkeyManager()

        # Register a test hotkey
        callback_called = False

        def test_callback():
            nonlocal callback_called
            callback_called = True

        manager.register_hotkey(
            "test",
            "ctrl+cmd+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=test_callback,
        )

        # Test with invalid inputs that could happen in real scenarios
        invalid_inputs = [
            None,
            "invalid_string",
            123,
            [],
            {},
            object(),
        ]

        for invalid_input in invalid_inputs:
            # Reset state
            manager.pressed_keys.clear()
            manager.active_combination = None
            callback_called = False

            # This should not crash or corrupt state
            try:
                manager._on_key_press(invalid_input)
            except Exception as e:
                # Should not raise exceptions
                assert False, f"Invalid input {invalid_input} caused exception: {e}"

            # State should remain clean
            assert len(manager.pressed_keys) == 0, (
                f"Invalid input {invalid_input} corrupted pressed_keys"
            )
            assert manager.active_combination is None, (
                f"Invalid input {invalid_input} corrupted active_combination"
            )
            assert not callback_called, (
                f"Invalid input {invalid_input} triggered callback"
            )

    def test_malformed_key_objects(self):
        """Test handling of malformed key objects that might come from pynput."""
        manager = HotkeyManager()

        # Register a test hotkey
        callback_called = False

        def test_callback():
            nonlocal callback_called
            callback_called = True

        manager.register_hotkey(
            "test",
            "ctrl+cmd+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=test_callback,
        )

        # Test malformed key objects
        class MalformedKey:
            def __init__(self, name=None, char=None, error_on_access=False):
                self._name = name
                self._char = char
                self._error_on_access = error_on_access

            @property
            def name(self):
                if self._error_on_access:
                    raise Exception("Simulated pynput error")
                return self._name

            @property
            def char(self):
                if self._error_on_access:
                    raise Exception("Simulated pynput error")
                return self._char

        malformed_keys = [
            MalformedKey(),  # No name or char
            MalformedKey(name="", char=""),  # Empty strings
            MalformedKey(error_on_access=True),  # Raises exception on access
        ]

        for key in malformed_keys:
            # Reset state
            manager.pressed_keys.clear()
            manager.active_combination = None
            callback_called = False

            # This should handle gracefully
            try:
                manager._on_key_press(key)
            except Exception as e:
                # Should not raise exceptions
                assert False, f"Malformed key {key} caused exception: {e}"

            # State should remain clean
            assert len(manager.pressed_keys) == 0, (
                f"Malformed key {key} corrupted pressed_keys"
            )
            assert manager.active_combination is None, (
                f"Malformed key {key} corrupted active_combination"
            )
            assert not callback_called, f"Malformed key {key} triggered callback"

    def test_concurrent_key_processing(self):
        """Test that rapid key presses don't cause state corruption."""
        manager = HotkeyManager()

        # Register a test hotkey
        callback_called = False

        def test_callback():
            nonlocal callback_called
            callback_called = True

        manager.register_hotkey(
            "test",
            "ctrl+cmd+space",
            HotkeyMode.SINGLE_PRESS,
            callback_press=test_callback,
        )

        class MockKey:
            def __init__(self, name):
                self.name = name

        # Simulate rapid key presses
        for _ in range(10):
            manager._on_key_press(MockKey("ctrl"))
            manager._on_key_press(MockKey("cmd"))
            manager._on_key_press(MockKey("space"))
            manager._on_key_release(MockKey("ctrl"))
            manager._on_key_release(MockKey("cmd"))
            manager._on_key_release(MockKey("space"))

        # State should be consistent
        assert len(manager.pressed_keys) == 0
        assert manager.active_combination is None
        assert manager.current_push_to_talk is None

    def test_escape_fires_while_processing(self):
        """Escape is the cancel key: it must work while a recording runs.

        The processing gate drops every other key while the system is busy,
        and escape used to sit behind it - so the one key whose whole job is
        to interrupt a busy system could never fire.
        """
        manager = HotkeyManager()
        manager.register_processing_callback(lambda: True)
        fired = []
        manager._handle_escape_key = lambda: fired.append(True)

        class MockKey:
            name = "esc"

        manager._on_key_press(MockKey())

        assert fired == [True]
        # And it is not treated as part of any combination.
        assert manager.pressed_keys == set()
        assert manager.active_combination is None

    def test_stuck_keys_not_evicted_during_push_to_talk(self):
        """A held push-to-talk combination is held on purpose, not stuck.

        Evicting it at the timeout lost the release that ends the recording:
        letting go after a long sentence did nothing, and the microphone ran
        on to the maximum-duration watchdog.
        """
        manager = HotkeyManager()
        manager.current_push_to_talk = "transcribe"
        manager.active_combination = "transcribe"
        manager.pressed_keys = {"cmd", "alt"}
        manager.key_press_times = {"cmd": 0.0, "alt": 0.0}

        manager._evict_stuck_keys(manager.stuck_key_timeout + 100)

        assert manager.pressed_keys == {"cmd", "alt"}
        assert manager.current_push_to_talk == "transcribe"
        assert manager.active_combination == "transcribe"

    def test_stuck_keys_evicted_when_idle(self):
        """With no push-to-talk active, a key held past the timeout is stuck."""
        manager = HotkeyManager()
        manager.pressed_keys = {"cmd"}
        manager.key_press_times = {"cmd": 0.0}
        manager.last_key_times = {"cmd": 0.0}
        manager.active_combination = "transcribe"

        manager._evict_stuck_keys(manager.stuck_key_timeout + 100)

        assert manager.pressed_keys == set()
        assert manager.active_combination is None

    def test_set_emergency_callback_reaches_current_and_future_listeners(self):
        """A wedged-input rescue must surface instead of staying silent."""
        manager = HotkeyManager()
        notified = []
        cb = notified.append
        manager.set_emergency_callback(cb)
        assert manager._emergency_callback is cb

        listener = Mock()
        manager._evdev_listener = listener
        manager.set_emergency_callback(cb)
        assert listener.on_emergency is cb

    def test_set_emergency_callback_tolerates_backends_without_it(self):
        """Windows hook and pynput listeners have no emergency channel."""
        manager = HotkeyManager()
        manager._evdev_listener = Mock(spec=[])
        manager.set_emergency_callback(lambda reason: None)

    def test_sweep_input_delegates_and_survives(self):
        manager = HotkeyManager()
        assert manager.sweep_input() == 0  # no listener at all

        listener = Mock()
        listener.maybe_sweep_unheld_modifiers.return_value = 5
        manager._evdev_listener = listener
        assert manager.sweep_input() == 5

        listener.maybe_sweep_unheld_modifiers.side_effect = OSError("gone")
        assert manager.sweep_input() == 0

    def test_sweep_input_falls_back_to_raw_sweep(self):
        """Older listener objects only know the unguarded sweep."""
        manager = HotkeyManager()
        listener = Mock(spec=["sweep_unheld_modifiers"])
        listener.sweep_unheld_modifiers.return_value = 8
        manager._evdev_listener = listener
        # spec has no maybe_ variant: getattr returns None, raw sweep runs.
        assert manager.sweep_input() == 8

    def test_input_status_snapshot_and_fallback(self):
        manager = HotkeyManager()
        status = manager.input_status()
        assert status["backend"] == "none"

        listener = Mock()
        listener.status_snapshot.return_value = {"backend": "evdev", "alive": True}
        manager._evdev_listener = listener
        assert manager.input_status() == {"backend": "evdev", "alive": True}

        listener.status_snapshot.side_effect = OSError("gone")
        assert manager.input_status()["backend"] == "none"

    def test_heartbeat_restarts_a_pump_stale_listener(self):
        """Alive thread, dead pump: the old check saw nothing wrong."""
        manager = HotkeyManager()
        manager.is_running = True
        listener = Mock()
        listener.is_alive.return_value = True
        listener.pump_age_seconds.return_value = 45.0
        manager._evdev_listener = listener
        with patch.object(manager, "_restart_listener") as restart:
            manager._heartbeat_check()
        restart.assert_called_once()

    def test_heartbeat_leaves_a_pumping_listener_alone(self):
        manager = HotkeyManager()
        manager.is_running = True
        listener = Mock()
        listener.is_alive.return_value = True
        listener.pump_age_seconds.return_value = 0.4
        manager._evdev_listener = listener
        with patch.object(manager, "_restart_listener") as restart:
            manager._heartbeat_check()
        restart.assert_not_called()

    def test_heartbeat_restarts_a_dead_listener(self):
        """Pre-existing behavior, pinned down while refactoring the loop."""
        manager = HotkeyManager()
        manager.is_running = True
        listener = Mock()
        listener.is_alive.return_value = False
        manager._evdev_listener = listener
        with patch.object(manager, "_restart_listener") as restart:
            manager._heartbeat_check()
        restart.assert_called_once()

    def test_a_listener_that_fails_to_start_never_replaces_a_working_one(self):
        """The EBUSY loser used to be installed over the listener holding
        the grab, orphaning it: nothing could stop it, and it kept the
        keyboard from every restart after."""
        manager = HotkeyManager()
        working = Mock()
        manager._evdev_listener = working
        loser = Mock()
        loser.start.side_effect = RuntimeError("Cannot grab the keyboard")
        with pytest.raises(RuntimeError):
            manager._install_listener(loser)
        # The old one was stopped before the new one tried, so no grab is
        # left behind with nothing pointing at it.
        working.stop.assert_called_once()
        assert manager._evdev_listener is None

    def test_concurrent_starts_build_one_listener(self):
        """Setup and the watchdog both starting at login built two."""
        import threading

        # evdev exists on Linux only; without it the backend module cannot
        # even be imported, so there is nothing to patch on Windows.
        pytest.importorskip("evdev")
        import whisper_flow.hotkey_evdev_observer  # noqa: F401

        manager = HotkeyManager()
        built = []

        class SlowListener:
            def __init__(self):
                built.append(self)

            def register_hotkey(self, *a, **k):
                pass

            def start(self):
                time.sleep(0.2)

            def is_alive(self):
                return True

            def stop(self):
                pass

        with patch("whisper_flow.hotkey_manager._is_windows", return_value=False), \
                patch("whisper_flow.hotkey_manager._is_wayland", return_value=True), \
                patch("whisper_flow.hotkey_evdev_observer.EvdevHotkeyObserver", SlowListener), \
                patch.object(manager, "_start_heartbeat"):
            threads = [threading.Thread(target=manager.start) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert len(built) == 1
        assert manager._evdev_listener is built[0]

    def test_pump_age_unknown_without_backend(self):
        manager = HotkeyManager()
        assert manager._listener_pump_age() is None

    def test_is_alive_false_with_no_listener(self):
        """No backend yet: dead, not an exception."""
        assert HotkeyManager().is_alive() is False

    def test_is_alive_follows_the_backend(self):
        manager = HotkeyManager()
        manager._evdev_listener = Mock()
        manager._evdev_listener.is_alive.return_value = True
        assert manager.is_alive() is True
        manager._evdev_listener.is_alive.return_value = False
        assert manager.is_alive() is False

    def test_is_alive_survives_a_broken_backend(self):
        manager = HotkeyManager()
        manager._evdev_listener = Mock()
        manager._evdev_listener.is_alive.side_effect = OSError("gone")
        assert manager.is_alive() is False

    def test_restart_listener_replaces_a_dead_backend(self):
        """``start()`` no-ops while is_running, so a dead listener stayed
        dead: the daemon's heal logged "revived" every fifteen seconds."""
        pytest.importorskip("evdev")
        manager = HotkeyManager()
        manager._portal_failed = True
        built = []

        class Listener:
            def __init__(self):
                self.alive = True
                built.append(self)

            def register_hotkey(self, *args, **kwargs):
                pass

            def start(self):
                self.alive = True

            def is_alive(self):
                return self.alive

            def stop(self):
                self.alive = False

        with patch("whisper_flow.hotkey_manager._is_windows",
                   return_value=False), \
                patch("whisper_flow.hotkey_manager._is_wayland",
                      return_value=True), \
                patch("whisper_flow.hotkey_evdev_observer."
                      "EvdevHotkeyObserver", Listener), \
                patch.object(manager, "_start_heartbeat"):
            manager.start()
            first = manager._evdev_listener
            first.alive = False
            assert manager.is_alive() is False

            assert manager.restart_listener() is True

        assert len(built) == 2
        assert manager._evdev_listener is built[1]
        assert manager._evdev_listener is not first

    def test_restart_listener_starts_after_a_failed_setup(self):
        """Setup can fail before is_running is ever set; heal must start it."""
        pytest.importorskip("evdev")
        manager = HotkeyManager()
        manager._portal_failed = True
        built = []

        class Listener:
            def __init__(self):
                built.append(self)

            def register_hotkey(self, *args, **kwargs):
                pass

            def start(self):
                pass

            def is_alive(self):
                return True

            def stop(self):
                pass

        with patch("whisper_flow.hotkey_manager._is_windows",
                   return_value=False), \
                patch("whisper_flow.hotkey_manager._is_wayland",
                      return_value=True), \
                patch("whisper_flow.hotkey_evdev_observer."
                      "EvdevHotkeyObserver", Listener), \
                patch.object(manager, "_start_heartbeat"):
            assert manager.is_running is False
            assert manager.restart_listener() is True

        assert len(built) == 1
        assert manager.is_running is True

    def test_portal_gets_the_chord_in_the_order_it_was_written(self):
        """The last modifier of a modifiers-only chord is the key in the
        portal's trigger, so sorting the parsed set turned ``super+alt``
        into ``Alt+Super_L`` instead of ``Meta+Alt``."""
        manager = HotkeyManager()
        manager.register_hotkey(
            "transcribe", "super+alt", HotkeyMode.PUSH_TO_TALK,
            lambda: None)
        seen = {}

        class Listener:
            def __init__(self, on_bind_complete=None):
                pass

            def register_hotkey(self, name, keys, *args, **kwargs):
                seen[name] = keys

            def start(self):
                pass

            def stop(self):
                pass

            def is_alive(self):
                return True

        with patch("whisper_flow.hotkey_portal.PortalHotkeyListener",
                   Listener), \
                patch.object(manager, "_start_heartbeat"):
            manager._start_portal()

        assert seen["transcribe"] == "super+alt"

    def test_portal_is_retried_only_after_the_backoff(self, monkeypatch):
        manager = HotkeyManager()
        manager._portal_failed = True
        manager._portal_retry_at = 1000.0

        monkeypatch.setattr("whisper_flow.hotkey_manager.time.monotonic",
                            lambda: 999.0)
        with patch.object(manager, "_start_portal") as portal, \
                patch.object(manager, "_start_evdev"):
            manager._start_wayland_locked()
            portal.assert_not_called()
            assert manager._portal_failed is True

        monkeypatch.setattr("whisper_flow.hotkey_manager.time.monotonic",
                            lambda: 1001.0)
        with patch.object(manager, "_start_portal") as portal, \
                patch.object(manager, "_start_evdev"):
            manager._start_wayland_locked()
            portal.assert_called_once()
            assert manager._portal_failed is False

    def test_portal_start_failure_arms_the_retry_backoff(self):
        manager = HotkeyManager()
        with patch.object(manager, "_start_portal",
                          side_effect=RuntimeError("no portal")), \
                patch.object(manager, "_start_evdev"):
            manager._start_wayland_locked()
        assert manager._portal_failed is True
        assert manager._portal_retry_at > time.monotonic()

    def test_restart_listener_reports_a_backend_that_stays_dead(self):
        pytest.importorskip("evdev")
        manager = HotkeyManager()
        manager._portal_failed = True
        manager.is_running = True

        class DeadListener:
            def register_hotkey(self, *args, **kwargs):
                pass

            def start(self):
                raise RuntimeError("no keyboard devices")

            def is_alive(self):
                return False

            def stop(self):
                pass

        with patch("whisper_flow.hotkey_manager._is_windows",
                   return_value=False), \
                patch("whisper_flow.hotkey_manager._is_wayland",
                      return_value=True), \
                patch("whisper_flow.hotkey_evdev_observer."
                      "EvdevHotkeyObserver", DeadListener):
            assert manager.restart_listener() is False
