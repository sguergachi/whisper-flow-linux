"""Pytest configuration and fixtures for whisper-flow tests."""

import os

# Add src to path for imports
import sys
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# xvfb-run only sets DISPLAY. On a Wayland desktop GTK still finds the real
# session and opens every test window on the developer's screen.
if "xvfb-run" in os.environ.get("XAUTHORITY", ""):
    os.environ.pop("WAYLAND_DISPLAY", None)
    os.environ["GDK_BACKEND"] = "x11"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_settings_prewarm: let WhisperFlowDaemon.prewarm_settings run")


@pytest.fixture(autouse=True)
def block_settings_prewarm(request, monkeypatch):
    """No daemon built for a test pre-starts the settings window.

    On Windows it does that from a background thread that first waits for
    the overlay - so it outlived the test that built it, started a real
    settings process and a watcher thread inside some later test, and that
    test's patched threading.Thread counted it as its own. A test about the
    prewarm itself asks for it.
    """
    if request.node.get_closest_marker("real_settings_prewarm"):
        return
    from whisper_flow.daemon import WhisperFlowDaemon

    monkeypatch.setattr(WhisperFlowDaemon, "prewarm_settings",
                        lambda self: None)


@pytest.fixture(autouse=True)
def leave_the_running_app_its_pid_file(tmp_path_factory, monkeypatch):
    """A daemon run by a test wrote its own number over the real app's, and
    one that finds the real app's lock would now stop it and take over."""
    from whisper_flow import daemon

    path = tmp_path_factory.mktemp("pid") / "daemon.pid"
    monkeypatch.setattr(daemon, "_pid_file", lambda: path)
    monkeypatch.setattr(daemon, "_lock_file",
                        lambda: path.with_name("daemon.lock"))


@pytest.fixture(autouse=True)
def block_real_typing_device(monkeypatch):
    """Unit tests must never inject keys into the developer's desktop."""
    from whisper_flow import type_inject

    monkeypatch.setattr(type_inject, "UInput", Mock(
        side_effect=PermissionError("real typing devices are disabled in tests")),
        raising=False)


@pytest.fixture
def temp_config_dir():
    """Create a temporary configuration directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_path = Path(temp_dir)
        yield config_path


@pytest.fixture
def mock_config():
    """Create a mock configuration object."""
    config = Mock()
    config.sample_rate = 16000
    config.frame_ms = 30
    config.vad_mode = 3
    config.silence_timeout = 2.0
    config.mic_device_index = None
    config.daemon_enabled = True
    config.hotkey_transcribe = "ctrl+shift+t"
    config.hotkey_auto_transcribe = "ctrl+shift+a"
    config.notification_timeout = 5000
    config.pystray_backend = "gtk"
    config.auto_stop_silence_duration = 2.0
    config.config_dir = Path("/tmp/test-config")
    return config


@pytest.fixture
def mock_system_manager():
    """A mock that can only do what SystemManager can actually do.

    spec= matters here. A bare Mock invents any attribute asked of it, so a
    test calling a method that does not exist passes happily while the real
    call raises AttributeError - which is exactly how the clipboard in the
    failure reports shipped broken: the daemon called copy_to_clipboard, the
    method was named _copy_to_clipboard, and every test mocked the name it
    wanted rather than the name that existed.
    """
    from whisper_flow.system import SystemManager

    manager = Mock(spec=SystemManager)
    manager.notify.return_value = None
    manager.get_active_window_title.return_value = "Test Window"
    manager.get_highlighted_text.return_value = None
    manager.paste_text.return_value = True
    manager.copy_to_clipboard.return_value = True
    return manager


@pytest.fixture
def mock_audio_recorder():
    """Create a mock audio recorder."""
    recorder = Mock()
    recorder.record_push_to_talk.return_value = "/tmp/test_audio.wav"
    recorder.record_until_silence.return_value = "/tmp/test_audio.wav"
    return recorder


@pytest.fixture
def mock_transcription_service():
    """Create a mock transcription service."""
    service = Mock()
    service.transcribe_audio.return_value = "This is a test transcript"
    return service


@pytest.fixture
def sample_audio_file():
    """Create a sample audio file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
        # Create minimal WAV file for testing
        import struct
        import wave

        with wave.open(tmp_file.name, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            # Write 1 second of silence
            silence = struct.pack("<h", 0) * 16000
            wav_file.writeframes(silence)

        yield tmp_file.name

        # Cleanup
        try:
            os.unlink(tmp_file.name)
        except Exception:
            pass


@pytest.fixture(autouse=True)
def forget_the_learned_echo_path():
    """echo.py keeps what a recording's filter learned for the next one; a
    test must not start warm from whichever test ran before it."""
    from whisper_flow import echo
    echo._learned.clear()
    yield
    echo._learned.clear()


@pytest.fixture(autouse=True)
def forget_the_detected_accelerator():
    """Clear the accelerator cache between tests.

    detect_accelerator() answers once per process - nvidia-smi is far too
    slow to run six times while a window is being built - which would
    otherwise let whichever test ran first decide the answer for all of them.
    """
    from whisper_flow import backend

    backend._accelerator = None
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop(backend.ACCELERATOR_ENV, None)
        yield
    backend._accelerator = None


@pytest.fixture(autouse=True)
def suppress_warnings():
    """Suppress warnings during tests."""
    import warnings

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message=".*pkg_resources.*")


@pytest.fixture(autouse=True)
def mock_environment():
    """Mock environment variables for testing."""
    with patch.dict(
        os.environ,
        {
            "ALSA_SUPPRESS_WARNINGS": "1",
            "ALSA_PCM_CARD": "0",
            "ALSA_PCM_DEVICE": "0",
            "PYSTRAY_BACKEND": "gtk",
            # A test run makes no sound. Tests of the sounds turn them on.
            "WHISPER_FLOW_SOUNDS_ENABLED": "false",
            # Nor does it listen to what the machine is playing.
            "WHISPER_FLOW_ECHO_CANCELLATION": "false",
        },
    ):
        yield


@pytest.fixture(autouse=True)
def no_output_capture(monkeypatch):
    """No test captures the machine's real output (parec, WASAPI loopback),
    whatever its config says. Tests of the sources call them directly."""
    from whisper_flow import echo
    monkeypatch.setattr(echo, "_reference_source", lambda rate: None)
