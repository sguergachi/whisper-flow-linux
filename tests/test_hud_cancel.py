"""The HUD's close X cancels the dictation: nothing more is typed or pasted."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from whisper_flow import app as app_module
from whisper_flow.daemon import WhisperFlowDaemon
from whisper_flow.hud import CANCEL_SUFFIX


def _live_flow(monkeypatch, tmp_path):
    audio = tmp_path / "said.wav"
    audio.write_bytes(b"RIFF")
    events = []

    class Recorder:
        cancel_requested = False

        def record_push_to_talk(self, *a, **kw):
            return str(audio)

        def prepare_frames(self, frames):
            return frames

    class FakeLive:
        committed_text = "words already typed"
        delivery_failed = False
        diverged = False

        def __init__(self, **kw): pass
        def start(self): pass
        def stop(self): events.append("stop")
        def offer(self, frames): pass
        def quiesce(self): events.append("quiesce")
        def finalize(self, text): events.append(("finalize", text))

    monkeypatch.setattr(app_module, "LiveTranscriber", FakeLive)
    flow = app_module.WhisperFlow.__new__(app_module.WhisperFlow)
    flow.transcription_service = Mock()
    flow.system_manager = Mock()
    flow.audio_recorder = Recorder()
    flow.config = Mock(sample_rate=16000, live_interval=0.9)
    return flow, events


def test_closing_during_the_closing_pass_drops_the_transcript(monkeypatch, tmp_path):
    flow, events = _live_flow(monkeypatch, tmp_path)

    def closing_pass(path):
        flow.abort()                 # the X, pressed while it was decoding
        return "the rest of the sentence"

    flow._transcribe_allowing_for_a_whisper = closing_pass
    assert flow.run_voice_flow_push_to_talk_live("super+alt", Mock()) is False
    assert not [e for e in events if isinstance(e, tuple)], "the tail was typed"
    assert "stop" in events
    assert flow._discarded                    # no failure report for it
    flow.system_manager.paste_text.assert_not_called()
    flow.system_manager.copy_to_clipboard.assert_not_called()


def test_abort_stops_live_typing_and_the_recording_at_once():
    flow = app_module.WhisperFlow.__new__(app_module.WhisperFlow)
    flow.audio_recorder = SimpleNamespace(cancel_requested=False)
    flow._live = Mock()
    flow.abort()
    flow._live.stop.assert_called_once()
    assert flow.audio_recorder.cancel_requested is True
    assert flow._aborted and flow._discarded


def test_a_cancelled_one_shot_dictation_is_not_pasted(tmp_path):
    flow = app_module.WhisperFlow.__new__(app_module.WhisperFlow)
    flow.system_manager = Mock()
    flow._aborted = True
    flow._transcribe_allowing_for_a_whisper = lambda path: "hello"
    audio = tmp_path / "a.wav"
    audio.write_bytes(b"RIFF")
    assert flow._process_recorded_audio(str(audio)) is False
    flow.system_manager.paste_text.assert_not_called()


def test_the_daemon_cancels_when_the_marker_appears(tmp_path):
    daemon = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    cancelled = []
    daemon.cancel_dictation = cancelled.append
    level = str(tmp_path / "x.levels")
    app, done = object(), threading.Event()
    watcher = threading.Thread(target=daemon._watch_hud_cancel,
                               args=(app, level, done))
    watcher.start()
    time.sleep(0.1)
    open(level + CANCEL_SUFFIX, "w").close()
    watcher.join(2)
    assert cancelled == [app]
    done.set()


def test_a_stale_marker_does_not_cancel_the_next_dictation(tmp_path):
    daemon = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    cancelled = []
    daemon.cancel_dictation = cancelled.append
    level = str(tmp_path / "x.levels")
    open(level + CANCEL_SUFFIX, "w").close()      # left by a dead overlay
    done = threading.Event()
    watcher = threading.Thread(target=daemon._watch_hud_cancel,
                               args=(object(), level, done))
    watcher.start()
    time.sleep(0.2)
    done.set()
    watcher.join(2)
    assert cancelled == []


def test_cancel_dictation_aborts_and_stops_a_live_recording():
    daemon = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    daemon.is_recording = True
    daemon.cancel_recording = Mock()
    app = Mock()
    daemon.cancel_dictation(app)
    app.abort.assert_called_once()
    daemon.cancel_recording.assert_called_once()
    daemon.is_recording = False                   # processing: abort only
    daemon.cancel_recording.reset_mock()
    daemon.cancel_dictation(app)
    daemon.cancel_recording.assert_not_called()
