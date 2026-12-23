"""Unit tests for the WhisperFlow daemon."""

import sys
import time
from unittest.mock import Mock, patch

import pytest

from whisper_flow import daemon as daemon_module
from whisper_flow.daemon import WhisperFlowDaemon


class TestWhisperFlowDaemon:
    """Test the WhisperFlow daemon class."""

    def test_init(self, temp_config_dir):
        """Test daemon initialization."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            assert daemon.config == mock_config
            assert daemon.tray_icon is None
            assert daemon.is_running is False
            assert daemon.is_recording is False
            assert daemon.current_mode is None
            assert daemon.recording_thread is None
            assert daemon.stop_recording_event is None

            # Check that HotkeyManager was initialized
            assert daemon.hotkey_manager == mock_hotkey_manager
            mock_hotkey_manager_class.assert_called_once()

            # Check that WhisperFlow instances were created for different modes
            assert mock_app_class.call_count == 2

    def test_setup_hotkeys(self, temp_config_dir):
        """Test hotkey setup with HotkeyManager."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            # setup_hotkeys() prewarms the settings window, and on a machine
            # with a display that really launches one - a resident settings
            # process whose window-watch thread then leaks Popen calls into
            # whichever later test happens to have the mock up.
            patch.object(WhisperFlowDaemon, "_start_tool_window",
                         return_value=False),
            patch("whisper_flow.daemon.subprocess.Popen"),
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.setup_hotkeys()

            # Verify that hotkeys were registered
            assert mock_hotkey_manager.register_hotkey.call_count == 2
            mock_hotkey_manager.start.assert_called_once()

            # Check that the correct hotkeys were registered
            register_calls = mock_hotkey_manager.register_hotkey.call_args_list

            from whisper_flow.hotkey_manager import HotkeyMode

            # Verify transcribe hotkey
            transcribe_call = register_calls[0]
            assert transcribe_call[1]["name"] == "transcribe"
            assert transcribe_call[1]["keys"] == "ctrl+cmd"
            assert transcribe_call[1]["mode"] == HotkeyMode.PUSH_TO_TALK
            assert transcribe_call[1]["callback_release"] is not None

            # Verify auto_transcribe hotkey
            auto_transcribe_call = register_calls[1]
            assert auto_transcribe_call[1]["name"] == "auto_transcribe"
            assert auto_transcribe_call[1]["keys"] == "ctrl+cmd+space"
            assert auto_transcribe_call[1]["mode"] == HotkeyMode.SINGLE_PRESS

    def test_test_configuration_success(self, temp_config_dir):
        """Test configuration testing with successful validation."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app.run_comprehensive_validation.return_value = {
                "api_config": [
                    {"name": "Test 1", "status": "pass", "message": "OK"},
                    {"name": "Test 2", "status": "pass", "message": "OK"},
                ],
                "system_deps": [
                    {"name": "Test 3", "status": "pass", "message": "OK"},
                ],
            }
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app

            daemon.test_configuration(None, None)

            mock_app.run_comprehensive_validation.assert_called_once()
            mock_notify.assert_called_once_with(
                "Everything is set up correctly (3 checks passed)",
            )

    def test_test_configuration_with_warnings(self, temp_config_dir):
        """Test configuration testing with warnings."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app.run_comprehensive_validation.return_value = {
                "api_config": [
                    {"name": "Test 1", "status": "pass", "message": "OK"},
                    {"name": "Test 2", "status": "warn", "message": "Warning"},
                ],
            }
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app

            daemon.test_configuration(None, None)

            # A problem now names itself instead of being counted, so it can
            # be acted on without opening a log.
            sent = mock_notify.call_args[0][0]
            assert "Test 2" in sent and "Warning" in sent

    def test_test_configuration_with_failures(self, temp_config_dir):
        """Test configuration testing with failures."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app.run_comprehensive_validation.return_value = {
                "api_config": [
                    {"name": "Test 1", "status": "pass", "message": "OK"},
                    {"name": "Test 2", "status": "fail", "message": "Failed"},
                ],
            }
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app

            daemon.test_configuration(None, None)

            sent = mock_notify.call_args[0][0]
            assert "Test 2" in sent, sent   # the failure names itself

    def test_test_configuration_exception(self, temp_config_dir):
        """Test configuration testing when an exception occurs."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app.run_comprehensive_validation.side_effect = Exception("Test error")
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app

            daemon.test_configuration(None, None)

            mock_notify.assert_called_once_with(
                "Couldn't check the setup: Test error",
            )

    def test_stop_daemon(self, temp_config_dir):
        """Test stopping the daemon."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_running = True
            daemon.tray_icon = Mock()

            daemon.stop_daemon()

            assert daemon.is_running is False
            mock_notify.assert_called_once_with("Whisper Flow is closing")
            daemon.tray_icon.stop.assert_called_once()

    def test_open_settings(self, temp_config_dir, monkeypatch):
        """Launches the settings window as its own process.

        subprocess must be patched: without it this test really opens a Tk
        window on the developer's desktop.
        """
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        # These tests cover click dispatch, not session socket discovery.
        monkeypatch.setattr("whisper_flow.daemon._has_display", lambda: True)
        # Popen is mocked below, which also swallows the nvidia-smi probe the
        # daemon runs to learn the accelerator. On a machine that actually
        # has nvidia-smi the probe dies on the mock instead, so pin the
        # answer and skip the probe altogether.
        monkeypatch.setattr(
            "whisper_flow.backend.detect_accelerator", lambda: "cpu")
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
            patch("whisper_flow.daemon.subprocess.Popen") as mock_popen,
            # The window-watch thread that replaces a closed window calls
            # prewarm_settings() from the background, and that is a second
            # Popen on the mock - and a real window in later tests, when the
            # patch is gone. The test is about one click, one window.
            patch.object(WhisperFlowDaemon, "prewarm_settings"),
            patch("whisper_flow.daemon.threading.Thread"),
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            mock_popen.return_value.poll.return_value = None

            daemon = WhisperFlowDaemon(temp_config_dir)

            daemon.open_settings(None, None)

            mock_popen.assert_called_once()
            argv = mock_popen.call_args[0][0]
            assert argv[1:] == ["-m", "whisper_flow.settings_gtk"]
            mock_notify.assert_not_called()

    def test_open_settings_debounces_rapid_clicks(self, temp_config_dir,
                                                  monkeypatch):
        """A click storm becomes one window, not one "show" per click.

        The tray message loop stalls while the window process is started, so
        clicks made in that window queue up and then all fire; each one used
        to write another show and re-run the raise/acrylic work in the
        settings process - the storm under which it was seen to die on
        Windows. Clicks inside the debounce window must not reach it.
        """
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        monkeypatch.setattr("whisper_flow.daemon._has_display", lambda: True)
        monkeypatch.setattr(
            "whisper_flow.backend.detect_accelerator", lambda: "cpu")
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
            patch("whisper_flow.daemon.subprocess.Popen") as mock_popen,
            patch.object(WhisperFlowDaemon, "prewarm_settings"),
            patch("whisper_flow.daemon.threading.Thread"),
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            mock_popen.return_value.poll.return_value = None

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Eight clicks in the same second - the burst the log showed.
            for _ in range(8):
                daemon.open_settings(None, None)

            mock_popen.assert_called_once()

            # A deliberate re-raise a while later is a real request again: it
            # tells the live window to show itself rather than starting
            # another process.
            daemon._last_settings_click = 0.0
            daemon.open_settings(None, None)
            assert mock_popen.call_count == 1
            mock_popen.return_value.stdin.write.assert_called()
            mock_notify.assert_not_called()

    def test_get_app_for_mode_transcribe(self, temp_config_dir):
        """Test getting app instance for transcribe mode."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app

            result = daemon._get_app_for_mode("transcribe")

            assert result == mock_app

    def test_get_app_for_mode_auto_transcribe(self, temp_config_dir):
        """Test getting app instance for auto_transcribe mode."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.auto_transcribe_app = mock_app

            result = daemon._get_app_for_mode("auto_transcribe")

            assert result == mock_app

    def test_get_app_for_mode_unknown(self, temp_config_dir):
        """Test getting app instance for unknown mode."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app  # Default fallback

            result = daemon._get_app_for_mode("unknown_mode")

            assert result == mock_app

    def test_cancel_recording(self, temp_config_dir):
        """Test canceling recording."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_recording = True
            daemon.current_mode = "transcribe"
            daemon.cancel_recording()
            assert daemon.is_recording is False
            assert daemon.current_mode is None

    def test_stop_recording(self, temp_config_dir):
        """Test stopping recording."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_recording = True
            daemon.current_mode = "transcribe"
            daemon.recording_thread = Mock()
            daemon.stop_recording_event = Mock()
            daemon._stop_recording()
            assert daemon.is_recording is False
            assert daemon.current_mode is None

    def test_second_auto_press_stops_instead_of_queuing(self, temp_config_dir):
        """Tap auto again while listening must end the clip, not queue another."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app_class.return_value = Mock()
            mock_hotkey_manager_class.return_value = Mock()

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_recording = True
            daemon.is_processing = True
            daemon.current_mode = "auto_transcribe"
            daemon.stop_recording_event = Mock()
            daemon.notify = Mock()
            stopped = []
            daemon._stop_recording_if_active = (
                lambda mode: stopped.append(mode))

            daemon._handle_hotkey_press("auto_transcribe")

            assert stopped == ["auto_transcribe"]
            assert daemon.request_queue.empty()

    def test_stop_recording_if_active(self, temp_config_dir):
        """Test stopping recording only if the specified mode is active."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Test when recording and mode matches
            daemon.is_recording = True
            daemon.current_mode = "transcribe"
            daemon._stop_recording_if_active("transcribe")
            assert daemon.is_recording is False

            # Test when recording but mode doesn't match
            daemon.is_recording = True
            daemon.current_mode = "auto_transcribe"
            daemon._stop_recording_if_active("transcribe")
            assert daemon.is_recording is True  # Should not stop

    def test_notify(self, temp_config_dir):
        """Test notification functionality."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.system.subprocess.Popen"),
            patch("whisper_flow.system.shutil.which", return_value=True),
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config.notification_timeout = 5000
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_system_manager = Mock()
            mock_app.system_manager = mock_system_manager
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app
            daemon.notify("Test message")
            mock_system_manager.notify.assert_called_once_with("Test message")

    def test_notify_fallback(self, temp_config_dir):
        """Test notification fallback when notify-send is not available."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.system.shutil.which", return_value=None),
            patch("builtins.print") as mock_print  # noqa: F841,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_system_manager = Mock()
            mock_app.system_manager = mock_system_manager
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.transcribe_app = mock_app
            daemon.notify("Test message")
            mock_system_manager.notify.assert_called_once_with("Test message")

    def test_cleanup(self, temp_config_dir):
        """Test cleanup functionality."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config
            mock_app = Mock()
            mock_app_class.return_value = mock_app
            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_running = True
            daemon._cleanup()

            # Verify hotkey manager was stopped
            mock_hotkey_manager.stop.assert_called_once()
            assert daemon.is_running is False

    @pytest.mark.integration
    def test_create_tray_icon(self, temp_config_dir):
        """Test creating tray icon image."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            icon_image = daemon.create_tray_icon()

            assert icon_image is not None
            assert hasattr(icon_image, "size")

    @pytest.mark.integration
    def test_create_recording_icon(self, temp_config_dir):
        """Test creating recording icon image."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            icon_image = daemon.create_recording_icon()

            assert icon_image is not None
            assert hasattr(icon_image, "size")

    def test_watchdog_functionality(self, temp_config_dir):
        """Test watchdog functionality for detecting hangs."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch(
                "whisper_flow.daemon.WhisperFlowDaemon._force_stop_recording",
            ) as mock_force_stop,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config.max_recording_duration = 5.0  # Short duration for testing
            mock_config.watchdog_interval = 0.1  # Fast interval for testing
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)
            daemon.is_running = True

            # Start watchdog
            daemon._start_watchdog()

            # Simulate recording that exceeds duration limit
            daemon.is_recording = True
            daemon.recording_start_time = time.time() - 10.0  # 10 seconds ago
            daemon.recording_thread = Mock()
            daemon.recording_thread.is_alive.return_value = True

            # Let watchdog run for a moment
            time.sleep(0.2)

            # Check if force stop was called
            mock_force_stop.assert_called_with("it reached the maximum length")

    def test_processing_lock_timeout(self, temp_config_dir):
        """Test processing lock timeout functionality."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
            patch("whisper_flow.daemon.WhisperFlowDaemon.notify") as mock_notify,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config.processing_lock_timeout = 0.1  # Short timeout for testing
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Acquire lock manually to simulate contention
            daemon.processing_lock.acquire()

            # Try to process mode (should timeout)
            daemon._process_mode("transcribe")

            # Check if timeout notification was sent
            mock_notify.assert_called_with("Busy. Try again in a moment.")

            # Release lock
            daemon.processing_lock.release()

    def test_queue_request_timeout(self, temp_config_dir):
        """Test queue request timeout functionality."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config.queue_request_timeout = 1.0  # Short timeout for testing
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Add old request to queue
            old_time = time.time() - 10.0  # 10 seconds ago
            daemon.request_queue.put(("transcribe", old_time))

            # Process queue (should drop old request)
            daemon._process_next_in_queue()

            # Queue should be empty after dropping old request
            assert daemon.request_queue.empty()

    def test_audio_timeout_mechanism(self, temp_config_dir):
        """Test audio timeout mechanism in recording."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config.audio_read_timeout = 0.1
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app.run_voice_flow_push_to_talk_daemon.return_value = True
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Verify initial state
            assert not daemon.is_recording
            assert daemon.current_mode is None
            assert daemon.recording_start_time is None

            # Start recording
            daemon.start_recording("transcribe")

            # Do not assert daemon.is_recording here, as the thread may finish instantly in test context

            # Stop recording
            daemon._stop_recording()

            # Verify recording stopped
            assert not daemon.is_recording
            assert daemon.current_mode is None
            assert daemon.recording_start_time is None

    def test_hotkey_manager_heartbeat(self, temp_config_dir):
        """Test hotkey manager heartbeat functionality."""
        with (
            patch("whisper_flow.daemon.Config") as mock_config_class,
            patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
            patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        ):
            mock_config = Mock()
            mock_config.hotkey_transcribe = "ctrl+cmd"
            mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
            mock_config_class.return_value = mock_config

            mock_app = Mock()
            mock_app_class.return_value = mock_app

            mock_hotkey_manager = Mock()
            mock_hotkey_manager.get_health_status.return_value = {
                "is_running": True,
                "listener_alive": True,
                "heartbeat_age": 2.0,
                "active_bindings": 3,
                "pressed_keys": 0,
                "current_push_to_talk": None,
            }
            mock_hotkey_manager_class.return_value = mock_hotkey_manager

            daemon = WhisperFlowDaemon(temp_config_dir)

            # Test health status
            health = daemon.hotkey_manager.get_health_status()
            assert health["is_running"] is True
            assert health["listener_alive"] is True
            assert health["active_bindings"] == 3


def _stub_daemon(temp_config_dir):
    """A daemon with the configuration, apps and hotkeys mocked out."""
    mock_config = Mock()
    mock_config.hotkey_transcribe = "ctrl+cmd"
    mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
    mock_config.max_recording_duration = 300.0
    mock_config.watchdog_interval = 2.0
    mock_config.processing_lock_timeout = 5.0
    mock_config.queue_request_timeout = 30.0
    mock_config.logging_enabled = False
    mock_config.notifications_enabled = True
    with (
        patch("whisper_flow.daemon.Config", return_value=mock_config),
        patch("whisper_flow.daemon.WhisperFlow"),
        patch("whisper_flow.daemon.HotkeyManager"),
    ):
        return WhisperFlowDaemon(temp_config_dir)


class TestDaemonStability:
    """Guards on the failure paths that used to wedge the daemon."""

    @staticmethod
    def _hud_stop_watcher_spawned(daemon, mode):
        """Start a recording and say whether the HUD stop watcher went up."""
        from whisper_flow import daemon as daemon_module

        started = []
        real_thread = daemon_module.threading.Thread

        def spy(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            started.append(thread)
            return thread

        with (
            patch.object(daemon_module.threading, "Thread", side_effect=spy),
            patch.object(daemon, "_record_audio_thread"),  # no real recording
        ):
            daemon.start_recording(mode)
        watcher = any(t.name == "WhisperFlow-HUDStop" for t in started)
        # The patched recording thread never finishes, so settle the state
        # that would make the next start a no-op.
        daemon.is_recording = False
        daemon.current_mode = None
        daemon.stop_recording_event = None
        daemon.recording_thread = None
        return watcher

    def test_auto_modes_watch_for_the_stop_button(self, temp_config_dir):
        """Only the modes that show the stop button need to hear it."""
        daemon = _stub_daemon(temp_config_dir)
        assert self._hud_stop_watcher_spawned(daemon, "auto_transcribe")
        assert not self._hud_stop_watcher_spawned(daemon, "transcribe")

    def test_start_recording_rolls_back_state_when_startup_fails(self, temp_config_dir):
        """A failed start must not leave the daemon 'recording' forever.

        is_recording outlived the failure before: no thread existed to clear
        it, the watchdog ignores a recording with no thread, and every later
        press was dropped as "busy" for the rest of the daemon's life.
        """
        daemon = _stub_daemon(temp_config_dir)
        with patch(
            "whisper_flow.daemon.tempfile.mkstemp",
            side_effect=OSError("disk full"),
        ):
            with pytest.raises(OSError):
                daemon.start_recording("transcribe")

        assert daemon.is_recording is False
        assert daemon.current_mode is None
        assert daemon.recording_thread is None

    def test_process_mode_releases_everything_when_start_fails(self, temp_config_dir):
        """The processing lock must be free for the next press afterwards."""
        daemon = _stub_daemon(temp_config_dir)
        with patch.object(
            daemon, "start_recording", side_effect=RuntimeError("boom"),
        ):
            daemon._process_mode("transcribe")

        assert daemon.is_processing is False
        assert daemon.processing_lock.acquire(blocking=False)
        daemon.processing_lock.release()

    def test_stale_queued_request_does_not_block_the_one_behind_it(self, temp_config_dir):
        """Dropping an expired request must not strand a fresh one queued later."""
        daemon = _stub_daemon(temp_config_dir)
        stale = time.time() - (daemon.config.queue_request_timeout + 5)
        daemon.request_queue.put(("auto_transcribe", stale))
        daemon.request_queue.put(("auto_transcribe", time.time()))

        seen = []
        with patch.object(daemon, "_process_mode", side_effect=seen.append):
            daemon._process_next_in_queue()

        assert seen == ["auto_transcribe"]
        assert daemon.request_queue.empty()

    def test_notify_falls_back_when_the_tray_cannot_toast(self, temp_config_dir):
        """A tray backend without notifications must not swallow the message.

        The attempt consumes the rate-limit stamp, so the fallback would be
        suppressed as a repeat unless the stamp is handed back first.
        """
        daemon = _stub_daemon(temp_config_dir)
        manager = daemon.transcribe_app.system_manager
        manager.should_notify.return_value = True
        daemon.tray_icon = Mock()
        daemon.tray_icon.notify.side_effect = AttributeError("no toasts here")

        daemon.notify("hello")

        manager._last_notified.pop.assert_called_once_with("hello", None)
        manager.notify.assert_called_once_with("hello")


class TestSingleInstance:
    """A second daemon must not start and steal (or fail to steal) the grab."""

    def test_a_second_linux_daemon_is_refused(self, tmp_path, monkeypatch):
        if sys.platform == "win32":
            pytest.skip("Linux flock path")
        from whisper_flow import paths

        monkeypatch.setattr(paths, "lock_file", lambda: tmp_path / "daemon.lock")
        monkeypatch.setattr(daemon_module, "_lock_file", lambda: tmp_path / "daemon.lock")

        first = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        first._instance_lock = None
        second = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        second._instance_lock = None

        assert first._acquire_single_instance() is True
        assert second._acquire_single_instance() is False

        first._instance_lock.close()
        assert second._acquire_single_instance() is True
        second._instance_lock.close()

    def test_a_replacement_waits_for_the_daemon_it_replaces(
            self, tmp_path, monkeypatch):
        """Started by a restart while the old daemon is still going: it
        waits its turn instead of exiting as a second copy - which left no
        daemon at all, and "Couldn't restart" in the settings window."""
        if sys.platform == "win32":
            pytest.skip("Linux flock path")
        import os
        import threading
        from whisper_flow import restart
        monkeypatch.setattr(daemon_module, "_lock_file",
                            lambda: tmp_path / "daemon.lock")
        monkeypatch.setattr(daemon_module, "trace_stage", lambda name: None)
        monkeypatch.setenv(restart.REPLACING_ENV, "4321")

        old = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        old._instance_lock = None
        assert old._acquire_single_instance() is True
        # The test's own process is the one asking: put the marker back
        # for the replacement, which the old daemon's acquire took out.
        monkeypatch.setenv(restart.REPLACING_ENV, "4321")
        threading.Timer(0.5, old._instance_lock.close).start()

        new = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        new._instance_lock = None
        assert new._acquire_single_instance() is True
        new._instance_lock.close()
        # Taken out, so nothing the new daemon starts inherits it.
        assert restart.REPLACING_ENV not in os.environ

    def test_without_the_marker_a_second_copy_still_leaves_at_once(
            self, tmp_path, monkeypatch):
        if sys.platform == "win32":
            pytest.skip("Linux flock path")
        import time as _time
        from whisper_flow import restart
        monkeypatch.setattr(daemon_module, "_lock_file",
                            lambda: tmp_path / "daemon.lock")
        monkeypatch.delenv(restart.REPLACING_ENV, raising=False)
        first = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        first._instance_lock = None
        assert first._acquire_single_instance() is True
        second = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        second._instance_lock = None
        began = _time.monotonic()
        assert second._acquire_single_instance() is False
        assert _time.monotonic() - began < 1.0
        first._instance_lock.close()


class TestLiveSettings:
    """Settings saved without a restart reach the running daemon."""

    def _daemon(self, tmp_path):
        from whisper_flow.config import Config
        d = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
        d.config = Config(config_dir=tmp_path)
        d.transcribe_app = Mock(config=Config(config_dir=tmp_path))
        d.auto_transcribe_app = Mock(config=Config(config_dir=tmp_path))
        d.max_recording_duration = d.config.max_recording_duration
        d._settings_stamp = d._settings_file_stamp()
        return d

    def test_a_saved_live_setting_is_taken_up_by_every_config(self, tmp_path):
        d = self._daemon(tmp_path)
        (tmp_path / ".env").write_text(
            "WHISPER_FLOW_AUTO_STOP_SILENCE=42\n"
            "WHISPER_FLOW_MAX_RECORDING_DURATION=900\n"
            "WHISPER_FLOW_LIVE_TRANSCRIPTION=false\n", encoding="utf-8")
        d._take_saved_settings()
        for config in (d.config, d.transcribe_app.config,
                       d.auto_transcribe_app.config):
            assert config.auto_stop_silence_duration == 42.0
            assert config.max_recording_duration == 900.0
            assert config.live_transcription is False
        assert d.max_recording_duration == 900.0

    def test_a_setting_that_needs_a_restart_is_left_for_it(self, tmp_path):
        d = self._daemon(tmp_path)
        before = d.config.hotkey_transcribe
        (tmp_path / ".env").write_text(
            "WHISPER_FLOW_HOTKEY_TRANSCRIBE=ctrl+f9\n", encoding="utf-8")
        d._take_saved_settings()
        assert d.config.hotkey_transcribe == before

    def test_a_broken_file_changes_nothing_and_raises_nothing(self, tmp_path):
        d = self._daemon(tmp_path)
        (tmp_path / ".env").write_text(
            "WHISPER_FLOW_AUTO_STOP_SILENCE=banana\n", encoding="utf-8")
        before = d.config.auto_stop_silence_duration
        d._take_saved_settings()
        assert d.config.auto_stop_silence_duration == before


class TestTrayMenu:
    """What the menu says before anything is clicked."""

    @staticmethod
    def _items(daemon, monkeypatch):
        """Build the menu against a stand-in for pystray.

        The real one resolves a GTK backend during import and raises with no
        display, which is exactly the machine CI runs on. Nothing here needs
        a tray - only the titles the menu is built with.
        """
        import types

        fake = types.SimpleNamespace(
            Menu=lambda *items: list(items),
            MenuItem=lambda title, action, **kwargs: (title, kwargs),
        )
        monkeypatch.setattr(daemon_module, "_pystray", lambda: fake)
        return daemon.setup_tray_menu()

    def test_the_menu_names_the_build_it_is_running(self, temp_config_dir,
                                                    monkeypatch):
        """Which version is running was answerable only by copying a failure
        report. The tray menu is always one click away, so it says so."""
        daemon = _stub_daemon(temp_config_dir)

        items = self._items(daemon, monkeypatch)

        assert items[0][0] == f"Whisper Flow {daemon_module.build_version()}"

    def test_a_packaged_build_shows_its_stamp_not_the_source_version(
            self, temp_config_dir, monkeypatch, tmp_path):
        """The point of showing it is telling two builds apart; every build
        of a commit series carries the same __version__."""
        exe = tmp_path / "whisper-flow.exe"
        exe.write_bytes(b"")
        (tmp_path / "BUILD.txt").write_text("0.4.171", encoding="utf-8")
        monkeypatch.setattr(daemon_module.sys, "executable", str(exe))
        daemon = _stub_daemon(temp_config_dir)

        items = self._items(daemon, monkeypatch)

        assert items[0][0] == "Whisper Flow 0.4.171"

    def test_settings_is_the_default_tray_action(self, temp_config_dir,
                                                 monkeypatch):
        """Left-click on the tray icon must open Settings.

        pystray only activates a menu item on icon click when that item is
        marked default. Without it, a plain click does nothing on Windows
        (and on GTK StatusIcon), so the tray looks dead unless the user
        finds Settings in the right-click menu.
        """
        daemon = _stub_daemon(temp_config_dir)

        items = self._items(daemon, monkeypatch)

        settings = [item for item in items if item[0] == "Settings"]
        assert len(settings) == 1
        assert settings[0][1].get("default") is True
        defaults = [item for item in items if item[1].get("default")]
        assert defaults == settings


# ------------------------------------------------- wedged-input safety net
def _idle_daemon(temp_config_dir):
    """A daemon with config/apps/hotkeys mocked out, doing nothing."""
    from whisper_flow.daemon import WhisperFlowDaemon

    with (
        patch("whisper_flow.daemon.Config") as mock_config_class,
        patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
        patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
    ):
        mock_config = Mock()
        mock_config.hotkey_transcribe = "ctrl+cmd"
        mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
        mock_config.max_recording_duration = 300.0
        mock_config.watchdog_interval = 0.05
        mock_config.processing_lock_timeout = 300.0
        mock_config_class.return_value = mock_config
        mock_app_class.return_value = Mock()
        mock_hotkey_manager = Mock()
        mock_hotkey_manager_class.return_value = mock_hotkey_manager
        daemon = WhisperFlowDaemon(temp_config_dir)
    daemon.is_running = True
    daemon.is_recording = False
    daemon.is_processing = False
    return daemon, mock_hotkey_manager


def test_setup_hotkeys_wires_the_emergency_channel(temp_config_dir):
    """A freed keyboard with no explanation reads as the app flaking."""
    from whisper_flow.daemon import WhisperFlowDaemon

    with (
        patch("whisper_flow.daemon.Config") as mock_config_class,
        patch("whisper_flow.daemon.WhisperFlow") as mock_app_class,
        patch("whisper_flow.daemon.HotkeyManager") as mock_hotkey_manager_class,
        patch.object(WhisperFlowDaemon, "_start_tool_window",
                     return_value=False),
        patch("whisper_flow.daemon.subprocess.Popen"),
    ):
        mock_config = Mock()
        mock_config.hotkey_transcribe = "ctrl+cmd"
        mock_config.hotkey_auto_transcribe = "ctrl+cmd+space"
        mock_config_class.return_value = mock_config
        mock_app_class.return_value = Mock()
        mock_hotkey_manager = Mock()
        mock_hotkey_manager_class.return_value = mock_hotkey_manager

        daemon = WhisperFlowDaemon(temp_config_dir)
        daemon.setup_hotkeys()

        mock_hotkey_manager.set_emergency_callback.assert_called_once()
        emergency = mock_hotkey_manager.set_emergency_callback.call_args[0][0]
        with patch.object(WhisperFlowDaemon, "notify") as mock_notify:
            emergency("pump stalled 5.0s")
        note = mock_notify.call_args[0][0]
        assert "stuck keys" in note
        assert "pump stalled" in note


def test_watchdog_sweeps_idle_input(temp_config_dir):
    """The compositor-side stuck-modifier state heals itself while idle."""
    daemon, mock_hotkey_manager = _idle_daemon(temp_config_dir)
    daemon._start_watchdog()
    try:
        time.sleep(0.3)
    finally:
        daemon.is_running = False
        daemon.watchdog_thread.join(timeout=2)
    assert mock_hotkey_manager.sweep_input.called


def test_watchdog_leaves_input_alone_while_busy(temp_config_dir):
    """Mid-dictation the keyboard belongs to the user, not the janitor."""
    daemon, mock_hotkey_manager = _idle_daemon(temp_config_dir)
    daemon.is_processing = True
    daemon._start_watchdog()
    try:
        time.sleep(0.2)
    finally:
        daemon.is_running = False
        daemon.watchdog_thread.join(timeout=2)
    assert not mock_hotkey_manager.sweep_input.called


def test_diagnostics_reports_input_health(temp_config_dir):
    """A wedged keyboard should be visible in the pasted report."""
    daemon, mock_hotkey_manager = _idle_daemon(temp_config_dir)
    mock_hotkey_manager.input_status.return_value = {
        "backend": "evdev", "alive": True, "grabbed": 3,
        "pump_age_s": 0.4, "muted": 2, "held": 2,
        "disabled": False, "recoveries_60s": 1,
    }
    text = daemon._diagnostics("wedged keyboard report")
    assert "input             : backend=evdev alive=True grabbed=3" in text
    assert "recoveries=1" in text


def test_diagnostics_survives_a_dead_hotkey_manager(temp_config_dir):
    daemon, mock_hotkey_manager = _idle_daemon(temp_config_dir)
    mock_hotkey_manager.input_status.side_effect = OSError("gone")
    text = daemon._diagnostics("no input")
    assert "input             : unavailable" in text


# ------------------------------------------------- silent startup deaths
def test_auto_heal_give_up_leaves_a_crash_file(temp_config_dir):
    """No console, no tray this early: without a file there is nothing
    to diagnose a machine where the app simply never appears."""
    daemon, _ = _idle_daemon(temp_config_dir)
    with (
        patch.object(daemon, "_acquire_single_instance", return_value=True),
        patch.object(daemon, "_check_platform_support", return_value=None),
        patch.object(daemon, "_start_watchdog", return_value=None),
        patch.object(daemon, "setup_hotkeys",
                     side_effect=RuntimeError("boom")),
        patch.object(daemon, "_cleanup", return_value=None),
        patch.object(daemon, "notify", return_value=None),
        patch("time.sleep", return_value=None),
        patch("whisper_flow.daemon.write_crash_report") as mock_crash,
        patch("whisper_flow.daemon.reset_stage_log") as mock_reset,
        patch("whisper_flow.daemon.trace_stage") as mock_stage,
    ):
        daemon.run(foreground=True)
    mock_crash.assert_called_once()
    assert "gave up" in mock_crash.call_args[0][0]
    # The transcript stops where startup died: hotkeys raised, so the
    # stages end after the watchdog with no tray line ever recorded.
    mock_reset.assert_called_once()
    stages = [call[0][0] for call in mock_stage.call_args_list]
    assert stages[:3] == ["worker starting", "pid written",
                          "watchdog started"]
    assert not any("tray" in stage for stage in stages)


def test_stage_transcript_survives_to_a_file(tmp_path, monkeypatch):
    """The transcript is a plain file next to the crash log."""
    from whisper_flow.logging import reset_stage_log, trace_stage

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    reset_stage_log()
    trace_stage("worker starting")
    trace_stage("tray failed: boom")
    text = (tmp_path / ".config" / "whisper-flow"
            / "startup-stages.log").read_text(encoding="utf-8")
    assert "worker starting" in text
    assert "tray failed: boom" in text


def test_windows_entry_writes_a_crash_file_on_startup_failure(
        tmp_path, monkeypatch):
    """The windowed build has no console: a failed import or constructor
    must still leave a traceback behind."""
    import sys

    # Path.home() honours HOME on posix but USERPROFILE on Windows.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["whisper-flow.exe"])
    from whisper_flow import __main__win__ as win_main

    with patch("whisper_flow.daemon.WhisperFlowDaemon",
               side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            win_main.main()
    crash = (tmp_path / ".config" / "whisper-flow" / "startup-crash.log")
    assert crash.exists()
    text = crash.read_text(encoding="utf-8")
    assert text.startswith("whisper-flow startup crash")
    assert "boom" in text


# ------------------------------------------------- tray retry
def _tray_daemon(temp_config_dir):
    """A daemon whose icon/menu builds are cheap fakes."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.create_tray_icon = Mock(return_value=Mock())
    daemon.setup_tray_menu = Mock(return_value=Mock())
    return daemon


def test_tray_retry_rides_out_a_slow_desktop(temp_config_dir):
    """Two failures then a tray: the app is up, not headless."""
    daemon = _tray_daemon(temp_config_dir)
    icon = Mock()
    fake_pystray = Mock()
    fake_pystray.Icon.side_effect = [RuntimeError("no tray yet"),
                                     RuntimeError("no tray yet"), icon]
    mock_sleep = Mock()
    with (
        patch("whisper_flow.daemon._pystray", return_value=fake_pystray),
        patch("whisper_flow.daemon.trace_stage"),
    ):
        assert daemon._start_tray(retry_sleep=mock_sleep) is True
    assert fake_pystray.Icon.call_count == 3
    assert mock_sleep.call_count == 2
    icon.run.assert_called_once()


def test_tray_gives_up_after_three_attempts(temp_config_dir):
    daemon = _tray_daemon(temp_config_dir)
    fake_pystray = Mock()
    fake_pystray.Icon.side_effect = RuntimeError("no tray")
    mock_sleep = Mock()
    with (
        patch("whisper_flow.daemon._pystray", return_value=fake_pystray),
        patch("whisper_flow.daemon.trace_stage"),
    ):
        assert daemon._start_tray(retry_sleep=mock_sleep) is False
    assert fake_pystray.Icon.call_count == 3
    assert mock_sleep.call_count == 2


def test_tray_failure_is_loud_not_silent(temp_config_dir):
    """No tray must toast and go headless, never just vanish."""
    daemon = _tray_daemon(temp_config_dir)
    fake_pystray = Mock()
    fake_pystray.Icon.side_effect = RuntimeError("no tray")
    with (
        patch.object(daemon, "_acquire_single_instance", return_value=True),
        patch.object(daemon, "_check_platform_support", return_value=None),
        patch.object(daemon, "_start_watchdog", return_value=None),
        patch.object(daemon, "_start_managed_backend", return_value=None),
        patch.object(daemon, "_cleanup", return_value=None),
        patch.object(daemon, "notify") as mock_notify,
        patch.object(daemon, "run_headless_mode") as mock_headless,
        patch("whisper_flow.daemon._pystray", return_value=fake_pystray),
        patch("whisper_flow.daemon.reset_stage_log"),
        patch("whisper_flow.daemon.trace_stage"),
        patch("time.sleep", return_value=None),
    ):
        daemon.run(foreground=True)
    assert fake_pystray.Icon.call_count == 3
    mock_notify.assert_called_once()
    assert "tray" in mock_notify.call_args[0][0].lower()
    mock_headless.assert_called_once()


# ------------------------------------------------- startup never downloads
def _model_daemon(temp_config_dir, backend):
    """A daemon pointed at a local server with the given backend."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.config.manage_local_server = True
    daemon.config.local_whisper_url = ""
    daemon.backend = backend
    daemon.notify = Mock()
    return daemon


def test_startup_does_not_download_missing_models(temp_config_dir):
    """A fresh install used to reach the tray only after a half-hour
    download finished on the startup thread."""
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.is_installed.return_value = False
    daemon.backend.engine_removed_externally.return_value = None
    daemon._backend_start = Mock(return_value=None)
    with patch("threading.Thread") as mock_thread:
        daemon._start_managed_backend()
    daemon._backend_start.assert_called_once_with(
        "ggml-base.en-q8_0", allow_download=False)
    daemon.backend.install.assert_not_called()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("Downloading" in note for note in notes)
    mock_thread.assert_called_once()
    target = mock_thread.call_args[1]["target"]
    assert target == daemon._fetch_model_in_background
    assert mock_thread.call_args[1]["daemon"] is True
    mock_thread.return_value.start.assert_called_once()


def test_background_fetch_adopts_a_landed_model(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.install.return_value = True
    daemon.backend.installed_engine.return_value = "cpu"
    daemon._backend_start = Mock(return_value="http://127.0.0.1:8765")
    daemon._use_backend_url = Mock()

    daemon._fetch_model_in_background("ggml-base.en-q8_0")

    daemon.backend.install.assert_called_once_with("ggml-base.en-q8_0")
    daemon._use_backend_url.assert_called_once_with("http://127.0.0.1:8765")
    assert daemon._backend_model == "ggml-base.en-q8_0"
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("ready" in note for note in notes)


def test_background_fetch_is_ready_when_only_the_cli_can_decode(
        temp_config_dir, tmp_path):
    """A downloaded model with no surviving server is still transcription.

    The 0.4.361 machine: every whisper-server dies, whisper-cli decodes.
    Treating that as a failed install left the large model on disk and
    told the user to open Settings.
    """
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.install.return_value = True
    cli = tmp_path / "whisper-cli"
    cli.write_text("cli", encoding="utf-8")
    daemon.backend.cli_path.return_value = cli
    daemon._backend_start = Mock(return_value=None)
    daemon._use_backend_url = Mock()

    daemon._fetch_model_in_background("ggml-large-v3-turbo")

    daemon._use_backend_url.assert_not_called()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("ready" in note for note in notes)


def test_background_fetch_reports_a_failed_download(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.install.return_value = False
    daemon._backend_start = Mock()

    daemon._fetch_model_in_background("ggml-base.en-q8_0")

    daemon._backend_start.assert_not_called()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("try again" in note.lower() for note in notes)


def test_present_but_broken_server_keeps_its_warning(temp_config_dir):
    """Files on disk, server dead: same message as before, no fetch."""
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.is_installed.return_value = True
    daemon._backend_start = Mock(return_value=None)
    with patch("threading.Thread") as mock_thread:
        daemon._start_managed_backend()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("couldn't start" in note for note in notes)
    mock_thread.assert_not_called()


def test_working_server_starts_synchronously(temp_config_dir):
    """The normal case is untouched: installed and healthy, straight up."""
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.setup_reason.return_value = ""
    daemon._backend_start = Mock(return_value="http://127.0.0.1:8765")
    daemon._use_backend_url = Mock()
    with patch("threading.Thread") as mock_thread:
        daemon._start_managed_backend()
    assert daemon._backend_model == "ggml-base.en-q8_0"
    mock_thread.assert_not_called()
    assert daemon.notify.call_count == 0


# ------------------------------------------------- hotkey auto-heal
def test_dead_listener_is_revived_once_then_throttled(temp_config_dir):
    """A start-failed listener revives on the next watchdog pass, then
    waits 15s between retries instead of rebuilding every 2s forever."""
    daemon, mock_manager = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.is_alive.return_value = False
    daemon.hotkey_manager.restart_listener.return_value = True
    daemon._hotkeys_set_up = True
    assert daemon._maybe_heal_hotkeys() is True
    daemon.hotkey_manager.restart_listener.assert_called_once()
    # Immediate second pass: throttled, no new attempt.
    assert daemon._maybe_heal_hotkeys() is False
    assert daemon.hotkey_manager.restart_listener.call_count == 1


def test_heal_reports_failure_when_no_listener_comes_back(temp_config_dir):
    """``start()`` used to no-op while is_running stayed true, and the
    daemon logged "revived" over a listener that never returned."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.is_alive.return_value = False
    daemon.hotkey_manager.restart_listener.return_value = False
    daemon._hotkeys_set_up = True
    assert daemon._maybe_heal_hotkeys() is False
    daemon.hotkey_manager.restart_listener.assert_called_once()
    daemon.hotkey_manager.start.assert_not_called()


def test_live_listener_is_left_alone(temp_config_dir):
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.is_alive.return_value = True
    assert daemon._maybe_heal_hotkeys() is False
    daemon.hotkey_manager.start.assert_not_called()


def test_no_heal_before_setup_has_started_the_listener(temp_config_dir):
    """The watchdog starts first. Healing a listener setup has not started
    yet raced setup's own start: two listeners, one orphaned holding the
    keyboard grab, and every restart for the session failing with EBUSY."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.is_alive.return_value = False
    assert daemon._maybe_heal_hotkeys() is False
    daemon.hotkey_manager.start.assert_not_called()


def test_setup_arms_the_heal_even_when_the_grab_fails(temp_config_dir):
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.start.side_effect = RuntimeError("busy")
    daemon.hud = Mock()
    daemon.notify = Mock()
    with patch.object(daemon, "prewarm_settings") as prewarm, \
            patch("threading.Thread"):
        daemon.setup_hotkeys()
    assert daemon._hotkeys_set_up is True
    # Settings is where someone whose hotkeys failed goes next.
    prewarm.assert_called_once()
    daemon.hud.prewarm.assert_called_once()


def test_failed_revive_reports_and_retries_later(temp_config_dir):
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hotkey_manager = Mock()
    daemon.hotkey_manager.is_alive.return_value = False
    daemon.hotkey_manager.restart_listener.return_value = False
    daemon._hotkeys_set_up = True
    assert daemon._maybe_heal_hotkeys() is False
    # Throttled even on failure: one attempt per window.
    assert daemon._maybe_heal_hotkeys() is False
    assert daemon.hotkey_manager.restart_listener.call_count == 1


# ------------------------------------------------- never block the hotkey
def test_recording_starts_without_waiting_for_the_server(temp_config_dir):
    """A cold GPU server takes ~20s; push-to-talk started only after the
    user released the keys, then instantly stopped with 0 frames."""
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.config.local_whisper_url = ""
    daemon.backend._process = None
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon._ensure_backend_running = Mock(return_value=True)
    with patch("threading.Thread") as mock_thread:
        daemon._warm_backend_for_recording()
    # Nothing synchronous: the ensure runs on a thread.
    daemon._ensure_backend_running.assert_not_called()
    mock_thread.assert_called_once()
    assert mock_thread.call_args[1]["daemon"] is True
    # And the thread target actually performs the ensure.
    mock_thread.call_args[1]["target"]()
    daemon._ensure_backend_running.assert_called_once_with(
        allow_download=False)


def test_warm_path_is_quiet_when_server_is_up(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.config.local_whisper_url = "http://127.0.0.1:8082"
    daemon.backend._process = Mock()
    daemon.backend._process.poll.return_value = None
    with patch("threading.Thread") as mock_thread:
        daemon._warm_backend_for_recording()
    mock_thread.assert_not_called()
    daemon.backend.working_model.assert_not_called()


def test_warm_path_warns_when_no_model_exists(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.config.local_whisper_url = ""
    daemon.backend._process = None
    daemon.backend.working_model.return_value = None
    with patch("threading.Thread") as mock_thread:
        daemon._warm_backend_for_recording()
    mock_thread.assert_not_called()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("No speech model" in note for note in notes)


# ------------------------------------------------- microphone following
def _mic_daemon(temp_config_dir, signature):
    """A daemon whose recorders all report the given input signature."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.hud = Mock()
    for app in (daemon.transcribe_app, daemon.auto_transcribe_app):
        app.audio_recorder.input_signature.return_value = signature
    return daemon


def test_first_mic_pass_records_silently(temp_config_dir):
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    assert daemon._maybe_switch_microphone() is False
    daemon.hud.toast.assert_not_called()


def test_new_default_mic_switches_and_toasts(temp_config_dir):
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    assert daemon._maybe_switch_microphone() is False  # baseline
    daemon.transcribe_app.audio_recorder.input_signature.return_value = (
        None, "Headset", frozenset({"Mic A", "Headset"}))
    assert daemon._maybe_switch_microphone() is True
    # One drop per app (the fixture shares a single app Mock, so one
    # recorder sees both drops).
    assert daemon.transcribe_app.audio_recorder.drop_warm_stream.call_count == 2
    daemon.hud.toast.assert_called_once_with("Mic: Headset")
    # Settled: the next pass is quiet.
    assert daemon._maybe_switch_microphone() is False
    assert daemon.hud.toast.call_count == 1


def test_unchanged_mic_stays_quiet(temp_config_dir):
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    daemon._maybe_switch_microphone()
    daemon.hud.reset_mock()
    assert daemon._maybe_switch_microphone() is False
    daemon.hud.toast.assert_not_called()


def test_dead_audio_never_switches(temp_config_dir):
    daemon = _mic_daemon(temp_config_dir, None)
    assert daemon._maybe_switch_microphone() is False
    daemon.hud.toast.assert_not_called()


def test_short_mic_name_drops_bus_tags():
    from whisper_flow.daemon import WhisperFlowDaemon

    assert (WhisperFlowDaemon._short_mic_name("USB Audio (hw:4,0)")
            == "USB Audio")
    assert (WhisperFlowDaemon._short_mic_name("Logitech BRIO: USB Audio")
            == "Logitech BRIO: USB Audio")


def test_toast_spawns_a_self_quitting_overlay_where_uncommandable(
        temp_config_dir, monkeypatch):
    """Linux overlays have no pipe: the toast is a dedicated process
    carrying its text in the environment, quitting on its own."""
    import subprocess

    from whisper_flow import hud as hud_module

    monkeypatch.setattr(hud_module, "RESIDENT", False)
    overlay = hud_module.HUD()
    spawned = []
    monkeypatch.setattr(overlay, "_overlay_command",
                        lambda: ["whisper-flow-hud"])
    monkeypatch.setattr(subprocess, "Popen",
                        lambda *a, **k: spawned.append((a, k)) or Mock())
    overlay.toast("Microphone: Headset")
    assert len(spawned) == 1
    _, kwargs = spawned[0]
    assert kwargs["env"]["WHISPER_FLOW_HUD_TEXT"] == "Microphone: Headset"
    assert kwargs["stdout"] is subprocess.DEVNULL


# ------------------------------------------------- live hardware detection
def _rescanning(daemon, monkeypatch, changed=True):
    """Have the OS report a hardware change; record the rescans it causes."""
    import whisper_flow.daemon as daemon_module

    calls = []
    monkeypatch.setattr(daemon, "_capture_hardware_changed", lambda: changed)
    monkeypatch.setattr(daemon_module.audio_module, "rescan_capture_hardware",
                        lambda recorders: calls.append(recorders) or True)
    return calls


def test_plug_in_rescans_and_toasts_the_new_default(temp_config_dir,
                                                    monkeypatch):
    """A headset plugged in mid-session must appear without a restart."""
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    rec = daemon.transcribe_app.audio_recorder
    _rescanning(daemon, monkeypatch, changed=False)
    assert daemon._maybe_switch_microphone() is False  # baseline
    daemon.hud.toast.reset_mock()
    # Hardware arrives: the OS says so, the rescan finds it.
    calls = _rescanning(daemon, monkeypatch)
    rec.input_signature.return_value = (
        None, "Headset", frozenset({"Mic A", "Headset"}))
    assert daemon._maybe_switch_microphone() is True
    assert len(calls) == 1
    daemon.hud.toast.assert_called_once_with("Mic: Headset")


def test_unplug_falls_back_to_what_remains(temp_config_dir, monkeypatch):
    daemon = _mic_daemon(temp_config_dir, (None, "Headset",
                                           frozenset({"Mic A", "Headset"})))
    rec = daemon.transcribe_app.audio_recorder
    _rescanning(daemon, monkeypatch, changed=False)
    assert daemon._maybe_switch_microphone() is False  # baseline
    daemon.hud.toast.reset_mock()
    _rescanning(daemon, monkeypatch)
    rec.input_signature.return_value = (None, "Mic A", frozenset({"Mic A"}))
    assert daemon._maybe_switch_microphone() is True
    daemon.hud.toast.assert_called_once_with("Mic: Mic A")


def test_the_rescan_covers_every_recorder(temp_config_dir, monkeypatch):
    """PortAudio scans only from a clean start of the whole process, so a
    rescan that leaves any recorder's instance alive sees nothing."""
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    calls = _rescanning(daemon, monkeypatch)
    daemon._maybe_switch_microphone()
    assert calls == [[daemon.transcribe_app.audio_recorder,
                      daemon.auto_transcribe_app.audio_recorder]]


def test_no_rescan_without_an_os_change(temp_config_dir, monkeypatch):
    """A rescan drops the held warm streams; it waits for a reason."""
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    calls = _rescanning(daemon, monkeypatch, changed=False)
    daemon._maybe_switch_microphone()
    daemon._maybe_switch_microphone()
    assert calls == []


def test_snd_tripwire_drives_the_rescan_on_linux(temp_config_dir,
                                                 monkeypatch):
    # The tripwire reads /dev/snd: a Linux-only path, so say so even on
    # the Windows runner (where the method is a deliberate no-op).
    monkeypatch.setattr(sys, "platform", "linux")
    daemon = _mic_daemon(temp_config_dir, (None, "Mic A", frozenset({"Mic A"})))
    daemon._last_snd_controls = frozenset({"/dev/snd/controlC0"})
    with __import__("unittest.mock", fromlist=["patch"]).patch(
            "glob.glob", return_value=["/dev/snd/controlC0"]):
        assert daemon._capture_hardware_changed() is False
    with __import__("unittest.mock", fromlist=["patch"]).patch(
            "glob.glob",
            return_value=["/dev/snd/controlC0", "/dev/snd/controlC1"]):
        assert daemon._capture_hardware_changed() is True


def test_endpoint_tripwire_drives_the_rescan_on_windows(temp_config_dir,
                                                        monkeypatch):
    import whisper_flow.daemon as daemon_module

    monkeypatch.setattr(sys, "platform", "win32")
    daemon, _ = _idle_daemon(temp_config_dir)
    states = iter([(("{a}", (("DeviceState", "1"),)),),
                   (("{a}", (("DeviceState", "1"),)),),
                   (("{a}", (("DeviceState", "8"),)),),
                   None])
    monkeypatch.setattr(daemon_module.audio_module,
                        "capture_endpoints_fingerprint", lambda: next(states))
    assert daemon._capture_hardware_changed() is False   # first look
    assert daemon._capture_hardware_changed() is False   # unchanged
    assert daemon._capture_hardware_changed() is True    # unplugged
    assert daemon._capture_hardware_changed() is False   # unreadable


def test_snd_tripwire_never_raises(temp_config_dir, monkeypatch):
    daemon, _ = _idle_daemon(temp_config_dir)
    monkeypatch.setattr("glob.glob", Mock(side_effect=OSError("no dev")))
    assert daemon._snd_controls_changed() is False
    monkeypatch.setattr("sys.platform", "win32")
    assert daemon._snd_controls_changed() is False


# ------------------------------------------------- doomed recordings refused
def _download_daemon(temp_config_dir, fresh_lock):
    """A daemon with no server and a controlled install.lock age."""
    import os
    import time

    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.notify = Mock()
    daemon.config.config_dir = str(temp_config_dir)
    daemon.config.local_whisper_url = ""
    daemon.backend._process = None
    if fresh_lock is not None:
        lock = temp_config_dir / "install.lock"
        lock.write_text("1234")
        old = time.time() - (5 if fresh_lock else 500)
        os.utime(lock, (old, old))
    return daemon


def test_recording_refused_while_engine_downloads(temp_config_dir):
    """No server + bytes landing: say so instead of a doomed recording."""
    daemon = _download_daemon(temp_config_dir, fresh_lock=True)
    assert daemon.start_recording("transcribe") is False
    assert daemon.is_recording is False
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("downloading" in note.lower() for note in notes)


def test_recording_proceeds_once_download_lands(temp_config_dir):
    """Stale lock (dead download) must never block the hotkey forever."""
    daemon = _download_daemon(temp_config_dir, fresh_lock=False)
    with (
        patch.object(daemon, "_warm_backend_for_recording",
                     return_value=None),
        patch.object(daemon, "_get_app_for_mode", return_value=Mock()),
        patch("threading.Thread"),
    ):
        assert daemon.start_recording("transcribe") is True
    assert daemon.is_recording is True


def test_recording_proceeds_with_no_download_at_all(temp_config_dir):
    daemon = _download_daemon(temp_config_dir, fresh_lock=None)
    with (
        patch.object(daemon, "_warm_backend_for_recording",
                     return_value=None),
        patch.object(daemon, "_get_app_for_mode", return_value=Mock()),
        patch("threading.Thread"),
    ):
        assert daemon.start_recording("transcribe") is True


def test_startup_names_external_engine_removal(temp_config_dir):
    """Marker + missing binary: say quarantine, not just 'downloading'."""
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.is_installed.return_value = False
    daemon.backend.engine_removed_externally.return_value = "cpu"
    daemon._backend_start = Mock(return_value=None)
    with patch("threading.Thread") as mock_thread:
        daemon._start_managed_backend()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("antivirus" in note.lower() for note in notes)
    mock_thread.assert_called_once()


def test_startup_without_removal_says_downloading(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.is_installed.return_value = False
    daemon.backend.engine_removed_externally.return_value = None
    daemon._backend_start = Mock(return_value=None)
    with patch("threading.Thread"):
        daemon._start_managed_backend()
    notes = [call[0][0] for call in daemon.notify.call_args_list]
    assert any("downloading" in note.lower() for note in notes)
    assert not any("antivirus" in note.lower() for note in notes)


# ------------------------------------------------- CLI fallback in healing
def _healing_setup(temp_config_dir, cli_text):
    """A daemon whose server heal fails and whose CLI says cli_text."""
    from unittest.mock import Mock

    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.notify = Mock()
    daemon._ensure_backend_running = Mock(return_value=False)
    daemon.backend.transcribe_file_cli = Mock(return_value=cli_text)
    daemon.backend.working_model = Mock(return_value="ggml-base.en-q8_0")
    app = Mock()

    def boom(*a, **k):
        raise RuntimeError("No whisper server configured")

    app.transcription_service.transcribe_audio.side_effect = boom
    app.transcription_service.local_url = None
    return daemon, app


def test_cli_mode_transcribes_without_touching_the_server(temp_config_dir):
    """The doctor said there is no server here; do not try to make one.

    Live ticks are still excluded - they would each pay a model load - but
    the final pass goes straight to whisper-cli instead of crash-looping the
    engine for a minute first.
    """
    daemon, app = _healing_setup(temp_config_dir, "hello cli")
    daemon.backend.cli_mode = Mock(return_value=True)

    assert daemon._healing_transcribe(app)("/tmp/clip.wav") == "hello cli"
    app.transcription_service.transcribe_audio.assert_not_called()
    daemon._ensure_backend_running.assert_not_called()


def test_cli_mode_refuses_to_revive_a_server(temp_config_dir):
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.backend.cli_mode = Mock(return_value=True)
    assert daemon._ensure_backend_running(allow_download=False) is False


def test_cli_mode_live_tick_stays_quiet(temp_config_dir):
    """In CLI mode a live pass returns None instead of failing noisily.

    There is no server for live passes and a model load per tick would
    bury the dictation; the closing pass decodes via whisper-cli.
    """
    daemon, app = _healing_setup(temp_config_dir, "hello cli")
    daemon.backend.cli_mode = Mock(return_value=True)
    healing = daemon._healing_transcribe(app)
    assert healing("/tmp/clip.wav", max_retries=1, timeout=1.0) is None
    daemon.backend.transcribe_file_cli.assert_not_called()


def test_cli_mode_suggests_the_shared_install_once(temp_config_dir,
                                                    monkeypatch):
    """Compatibility mode should point at the way out, exactly once."""
    import sys as _sys

    monkeypatch.setattr(_sys, "platform", "win32")
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.backend.working_model.return_value = "ggml-base.en-q8_0"
    daemon.backend.is_installed.return_value = True
    daemon.backend.cli_mode = Mock(return_value=True)
    daemon.backend.shared_store_seeded = Mock(return_value=False)
    daemon._backend_start = Mock(return_value=None)

    daemon._start_managed_backend()
    daemon._start_managed_backend()

    tips = [call[0][0] for call in daemon.notify.call_args_list
            if "Install for all users" in call[0][0]]
    assert len(tips) == 1


def test_backoff_notification_fires_once(temp_config_dir):
    """The per-minute backoff notify fired unattended for an hour (0.4.360).

    The log notes every backoff; the user is told on the first trip and
    then at most every half hour.
    """
    import time as _time

    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.notify = Mock()
    daemon.config.local_whisper_url = ""
    daemon.backend.working_model = Mock(return_value="ggml-base.en-q8_0")
    daemon.backend._process = None
    daemon._ensure_backend_running = Mock(return_value=False)
    now = _time.time()
    daemon._revive_failures = [now] * 5
    daemon._revive_backoff_until = 0.0
    daemon._last_backend_revive = 0.0
    daemon._start_watchdog()
    try:
        deadline = _time.time() + 2.0
        while daemon.notify.call_count == 0 and _time.time() < deadline:
            _time.sleep(0.05)
        assert daemon.notify.call_count == 1
        # Force a second trip inside the throttle window.
        daemon._revive_backoff_until = 0.0
        daemon._last_backend_revive = 0.0
        _time.sleep(0.4)
        assert daemon.notify.call_count == 1
    finally:
        daemon.is_running = False
        daemon.watchdog_thread.join(timeout=2)


def test_cli_mode_records_without_the_live_loop(temp_config_dir):
    """CLI mode has no server for live passes: plain push-to-talk instead."""
    from unittest.mock import Mock

    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.config.live_transcription = True
    daemon.backend.cli_mode = Mock(return_value=True)
    app = Mock()
    app.run_voice_flow_push_to_talk_daemon = Mock(return_value=True)
    app.run_voice_flow_push_to_talk_live = Mock(return_value=True)
    daemon._get_app_for_mode = Mock(return_value=app)
    daemon._show_hud_now = Mock()
    daemon._stop_recording = Mock()
    daemon._release_stuck_modifiers = Mock()
    daemon._finish_processing = Mock()
    daemon.stop_recording_event = Mock()
    daemon._level_file = None

    daemon._record_audio_thread("transcribe")

    app.run_voice_flow_push_to_talk_daemon.assert_called_once()
    app.run_voice_flow_push_to_talk_live.assert_not_called()


def test_fail_open_keyboard_buffers_until_hotkey_release(temp_config_dir):
    """Never inject letters while physical Super+Alt still reaches KDE."""
    daemon, hotkeys = _idle_daemon(temp_config_dir)
    daemon.config.live_transcription = True
    daemon.backend.cli_mode = Mock(return_value=False)
    hotkeys.input_status.return_value = {"backend": "evdev-observer"}
    app = Mock()
    app.run_voice_flow_push_to_talk_daemon = Mock(return_value=True)
    app.run_voice_flow_push_to_talk_live = Mock(return_value=True)
    daemon._get_app_for_mode = Mock(return_value=app)
    daemon._show_hud_now = Mock()
    daemon._stop_recording = Mock()
    daemon._release_stuck_modifiers = Mock()
    daemon._finish_processing = Mock()
    daemon.stop_recording_event = Mock()
    daemon._level_file = None

    daemon._record_audio_thread("transcribe")

    app.run_voice_flow_push_to_talk_daemon.assert_called_once()
    app.run_voice_flow_push_to_talk_live.assert_not_called()


def test_cli_fallback_saves_a_final_pass(temp_config_dir):
    daemon, app = _healing_setup(temp_config_dir, "hello cli")
    healing = daemon._healing_transcribe(app)
    assert healing("/tmp/clip.wav") == "hello cli"
    daemon.backend.transcribe_file_cli.assert_called_once()


def test_cli_fallback_skips_live_ticks(temp_config_dir):
    """A model load per second of speech would bury the live words."""
    import pytest

    daemon, app = _healing_setup(temp_config_dir, "hello cli")
    healing = daemon._healing_transcribe(app)
    with pytest.raises(RuntimeError, match="No whisper server"):
        healing("/tmp/clip.wav", max_retries=1, timeout=1.0)
    daemon.backend.transcribe_file_cli.assert_not_called()


def test_cli_blank_still_raises(temp_config_dir):
    import pytest

    daemon, app = _healing_setup(temp_config_dir, None)
    healing = daemon._healing_transcribe(app)
    with pytest.raises(RuntimeError, match="No whisper server"):
        healing("/tmp/clip.wav")


def test_backend_start_logs_swallowed_exceptions(temp_config_dir):
    """A raise in the fallback path must name itself, not vanish."""
    from whisper_flow.logging import recent_log

    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.backend = Mock()
    daemon.backend.start_with_fallback.side_effect = RuntimeError("boom-port")
    assert daemon._backend_start("ggml-base.en-q8_0") is None
    assert "boom-port" in recent_log(50)


def test_live_recovery_never_waits_for_model_start(temp_config_dir):
    daemon, app = _healing_setup(temp_config_dir, 'unused')
    daemon._warm_backend_for_recording = Mock()
    with pytest.raises(RuntimeError, match='No whisper server'):
        daemon._healing_transcribe(app)('clip.wav', max_retries=1)
    daemon._ensure_backend_running.assert_not_called()
    daemon._warm_backend_for_recording.assert_called_once()


def test_repeated_warm_requests_share_one_worker(temp_config_dir):
    daemon = _model_daemon(temp_config_dir, Mock())
    daemon.config.local_whisper_url = ''
    daemon.backend._process = None
    daemon.backend.working_model.return_value = 'ggml-base.en-q8_0'
    daemon._ensure_backend_running = Mock(return_value=True)
    with patch('threading.Thread') as thread:
        for _ in range(10):
            daemon._warm_backend_for_recording()
        thread.assert_called_once()
        thread.call_args.kwargs['target']()
        daemon._warm_backend_for_recording()
        assert thread.call_count == 2


def test_backend_status_notifies_each_episode_once(temp_config_dir):
    """Portal pending/denied must be visible, not silent and not spammy."""
    daemon, _ = _idle_daemon(temp_config_dir)
    daemon.notify = Mock()

    daemon._on_hotkey_backend_status("pending", "waiting")
    daemon._on_hotkey_backend_status("pending", "waiting")
    daemon._on_hotkey_backend_status("fallback", "denied")
    daemon._on_hotkey_backend_status("fallback", "denied")
    daemon._on_hotkey_backend_status("bound", "ok")

    messages = [call[0][0] for call in daemon.notify.call_args_list]
    assert len(messages) == 2
    assert any("Allow" in message for message in messages)
    assert any("basic shortcuts" in message for message in messages)


def test_portal_backend_streams_live(temp_config_dir):
    """A compositor-consumed chord is invisible to apps: streaming is safe."""
    daemon, hotkeys = _idle_daemon(temp_config_dir)
    daemon.config.live_transcription = True
    daemon.backend.cli_mode = Mock(return_value=False)
    hotkeys.input_status.return_value = {"backend": "portal"}
    app = Mock()
    app.run_voice_flow_push_to_talk_daemon = Mock(return_value=True)
    app.run_voice_flow_push_to_talk_live = Mock(return_value=True)
    daemon._get_app_for_mode = Mock(return_value=app)
    daemon._show_hud_now = Mock()
    daemon._stop_recording = Mock()
    daemon._release_stuck_modifiers = Mock()
    daemon._finish_processing = Mock()
    daemon.stop_recording_event = Mock()
    daemon._level_file = None

    daemon._record_audio_thread("transcribe")

    app.run_voice_flow_push_to_talk_live.assert_called_once()
    app.run_voice_flow_push_to_talk_daemon.assert_not_called()
