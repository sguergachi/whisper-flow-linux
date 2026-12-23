"""Guards on the capture-stream warm pool."""

import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whisper_flow.audio import AudioRecorder, capture_name_listed


def _recorder() -> AudioRecorder:
    """A recorder with no audio system; the warm pool does not need one."""
    config = Mock()
    config.vad_mode = 2
    config.frame_ms = 30
    config.sample_rate = 16000
    with patch("whisper_flow.audio.pyaudio", None):
        return AudioRecorder(config, Mock())


def _cancel_warm_timer(recorder: AudioRecorder) -> None:
    if recorder._warm_timer is not None:
        recorder._warm_timer.cancel()
        recorder._warm_timer = None


def test_windows_final_decode_preserves_voice_speed_even_with_legacy_225x(tmp_path, monkeypatch):
    recorder = _recorder()
    recorder.config.smart_voice_amplification = False
    recorder.config.trim_silence = False
    recorder.config.speedup_audio = 2.25
    recorder.config.config_dir = tmp_path
    monkeypatch.setattr(sys, "platform", "win32")
    samples = (np.sin(np.arange(16000) * 2 * np.pi * 440 / 16000) * 5000).astype(np.int16)
    frames = [samples[i:i+480].tobytes() for i in range(0, len(samples), 480)]
    path = tmp_path / "sent.wav"
    recorder._save_wav_file(str(path), frames)
    import wave
    with wave.open(str(path), "rb") as wav:
        assert wav.getnframes() == 16000
        assert wav.readframes(16000) == samples.tobytes()


def test_warm_stream_is_reused_when_the_chunk_matches():
    recorder = _recorder()
    stream = Mock()
    stream.is_active.return_value = False
    try:
        recorder._keep_stream_warm(stream, 480)

        assert recorder._open_input_stream(480) is stream
        stream.start_stream.assert_called_once()
        assert recorder._warm_stream is None
    finally:
        _cancel_warm_timer(recorder)


def test_stale_warm_timer_cannot_close_the_current_stream():
    """A timer firing for a superseded stream must find nothing to do.

    Cancelling a timer that has already begun firing does nothing, so the
    release runs anyway; without the identity check it closed the stream a
    newer recording had just stored, and the next press paid to reopen the
    microphone the pool was meant to keep warm.
    """
    recorder = _recorder()
    first, second = Mock(), Mock()
    try:
        recorder._keep_stream_warm(first, 480)
        recorder._keep_stream_warm(second, 480)
        first.close.assert_called_once()   # the displaced stream goes at once

        recorder._release_warm_stream(first)

        assert recorder._warm_stream is second
        second.close.assert_not_called()

        _cancel_warm_timer(recorder)
        recorder._release_warm_stream(second)
        assert recorder._warm_stream is None
        second.close.assert_called_once()
    finally:
        _cancel_warm_timer(recorder)


# ------------------------------------------------- the HUD's level file
def _frame_at(rms: int) -> bytes:
    """A 30ms frame whose RMS is exactly `rms`."""
    
    return np.full(480, rms, dtype=np.int16).tobytes()


def test_every_level_is_four_bytes_wide(tmp_path):
    """The overlay unpacks the file as int32s and nothing tells it otherwise.

    os.open defaults to text mode on Windows, where the CRT inserts a \r
    before every \n it is given - and 0x0A is a perfectly ordinary byte of a
    packed level. One of those shifts every later sample by a byte, and from
    there the overlay reads halves of neighbouring values as single ones.
    """
    import struct

    recorder = _recorder()
    path = tmp_path / "levels"
    path.write_bytes(b"")

    # 10, 266 and 2600 each carry an 0x0A; 13 carries the \r itself.
    written = [300, 10, 266, 2600, 13, 500]
    for rms in written:
        recorder._write_level(str(path), _frame_at(rms))

    raw = path.read_bytes()
    assert len(raw) == 4 * len(written), (
        f"{len(written)} levels wrote {len(raw)} bytes, not {4 * len(written)}")
    assert struct.unpack("<%di" % len(written), raw) == tuple(written)


def test_a_level_the_overlay_cannot_use_is_never_written(tmp_path):
    """Nothing above the RMS of full-scale 16-bit audio is a level at all."""
    import struct

    recorder = _recorder()
    path = tmp_path / "levels"
    path.write_bytes(b"")
    recorder._write_level(str(path), _frame_at(32767))

    (value,) = struct.unpack("<i", path.read_bytes())
    assert 0 <= value <= 32767


def test_the_level_before_cancelling_goes_beside_it_frame_for_frame(tmp_path):
    """The pill draws it behind the bars, so what was cancelled shows. The
    two files are paired by count, so a frame with no reading still writes
    one - its own level - and nothing is ever below the level in front."""
    import struct

    from whisper_flow.audio import ECHO_SUFFIX, UNMEASURED

    recorder = _recorder()
    path = tmp_path / "levels"
    path.write_bytes(b"")
    (tmp_path / ("levels" + ECHO_SUFFIX)).write_bytes(b"")
    recorder._write_level(str(path), _frame_at(300), 2000.0)
    recorder._write_level(str(path), _frame_at(300), UNMEASURED)
    recorder._write_level(str(path), _frame_at(300), 100.0)
    echo = (tmp_path / ("levels" + ECHO_SUFFIX)).read_bytes()
    assert struct.unpack("<3i", echo) == (2000, 300, 300)
    assert len(path.read_bytes()) == 12


def test_no_canceller_writes_no_second_file(tmp_path):
    from whisper_flow.audio import ECHO_SUFFIX

    recorder = _recorder()
    path = tmp_path / "levels"
    path.write_bytes(b"")
    recorder._write_level(str(path), _frame_at(300), None)
    recorder._write_level(str(path), _frame_at(300), 900.0)  # no file made
    assert not (tmp_path / ("levels" + ECHO_SUFFIX)).exists()


def test_windows_cancelling_is_accounted_for_once_per_recording(
        tmp_path, monkeypatch):
    """"It is not really cancelling" needs a number from the user's log:
    the microphone before Windows' canceller against after, per recording."""
    import whisper_flow.audio as audio_module
    from whisper_flow.audio import UNMEASURED

    said = []
    monkeypatch.setattr(audio_module, "log", said.append)
    recorder = _recorder()
    recorder._reset_snr_latch()
    path = tmp_path / "levels"
    path.write_bytes(b"")
    for _ in range(4):
        recorder._write_level(str(path), _frame_at(100), 1000.0)
    recorder._write_level(str(path), _frame_at(100), UNMEASURED)
    recorder._close_echo(None)
    line = [x for x in said if x.startswith("[ECHO] in all")]
    assert len(line) == 1 and "20.0dB taken out over 4 frames" in line[0]
    recorder._close_echo(None)                  # said once, not again
    assert len([x for x in said if x.startswith("[ECHO]")]) == 1


def test_a_capture_loop_held_up_says_so_a_few_times(monkeypatch):
    """The bars stall when the recorder comes back to the microphone late;
    the log has to say when that happened, and not 2000 times."""
    import whisper_flow.audio as audio_module

    said = []
    monkeypatch.setattr(audio_module, "log", said.append)
    clock = [100.0]
    monkeypatch.setattr(audio_module.time, "monotonic", lambda: clock[0])
    recorder = _recorder()
    recorder._reset_snr_latch()
    for gap in [0.03] * 5 + [0.4, 0.03, 0.6, 0.5, 0.9, 0.03]:
        recorder._note_stall()
        clock[0] += gap
    recorder._note_stall()
    stalls = [x for x in said if "held up" in x]
    assert len(stalls) == audio_module.CAPTURE_STALLS_LOGGED
    assert "400ms" in stalls[0]
    assert recorder._stalls == 4
    recorder._reset_snr_latch()             # the next recording starts clean
    recorder._note_stall()
    assert recorder._stalls == 0


def test_the_level_before_cancelling_comes_from_whichever_canceller_runs():
    from types import SimpleNamespace

    from whisper_flow.audio import UNMEASURED

    before = AudioRecorder._before_cancelling
    assert before(SimpleNamespace(in_rms=812.5), None) == 812.5
    assert before(SimpleNamespace(in_rms=None), None) == UNMEASURED
    windows = SimpleNamespace(native_aec=True, raw_rms=640.0)
    assert before(None, windows) == 640.0
    assert before(None, SimpleNamespace(native_aec=True)) == UNMEASURED
    # Both running: before both, from the meter beside Windows' call.
    assert before(SimpleNamespace(in_rms=300.0), windows) == 640.0
    # PortAudio, nothing cancelling: no second file at all.
    assert before(None, Mock()) is None


def test_cold_open_silence_is_skipped():
    """A freshly opened stream delivers zeros, then a ramp: cut to the signal.

    That silence made the floor read as a dead-silent room and the VAD's pad
    kept it in the trimmed file, where it poisoned the first transcription.
    """
    
    recorder = _recorder()
    rate = 16000
    frame = 480
    rng = np.random.default_rng(4)
    n = rate * 2
    audio = np.zeros(n)
    t = np.arange(n) / rate
    span = (t >= 0.5) & (t < 1.6)
    audio[span] = np.sin(2 * np.pi * 1800 * t[span]) * 80 + rng.normal(0, 30, span.sum())
    audio = np.clip(audio, -32768, 32767).astype(np.int16)
    frames = [audio[i:i+frame].tobytes() for i in range(0, len(audio)-frame+1, frame)]

    skipped = recorder._skip_cold_open_silence(frames)
    assert len(skipped) < len(frames)
    first = np.frombuffer(skipped[0], dtype=np.int16)
    # The frame the signal starts in is half zeros, so its mean is under the
    # threshold: that is the onset of the word, and it is kept. What must go
    # is the digital silence ahead of it.
    assert abs(first).mean() > 4.0, "the signal onset must survive"
    assert np.any(first != 0)
    assert len(frames) - len(skipped) >= 10, "the warm-up silence must go"


def test_whisper_with_a_small_mean_is_not_wrongly_skipped():
    """A genuine quiet whisper (frame mean ~50) must not look like warm-up."""
    
    recorder = _recorder()
    rate = 16000
    frame = 480
    rng = np.random.default_rng(5)
    n = rate * 2
    # No cold-open zeros: the stream is warm, the whisper is just quiet.
    audio = rng.normal(0, 8, n)
    t = np.arange(n) / rate
    span = (t >= 0.4) & (t < 1.6)
    audio[span] += np.sin(2 * np.pi * 1800 * t[span]) * 40
    audio = np.clip(audio, -32768, 32767).astype(np.int16)
    frames = [audio[i:i+frame].tobytes() for i in range(0, len(audio)-frame+1, frame)]

    skipped = recorder._skip_cold_open_silence(frames)
    # Room tone at mean ~8 is below the 30 threshold: nothing should be cut,
    # because the clip never had a warm-up to drop.
    assert len(skipped) == len(frames)


# ------------------------------------------------- input switching
def _pa_with(inputs, default):
    """A fake PortAudio: inputs is [(name, is_input)], default the name."""
    pa = Mock()
    infos = {}
    for index, (name, is_input) in enumerate(inputs):
        infos[index] = {"index": index, "name": name,
                        "maxInputChannels": 1 if is_input else 0,
                        "defaultSampleRate": 44100.0, "hostApi": 0}
    pa.get_device_count.return_value = len(infos)
    pa.get_device_info_by_index.side_effect = lambda i: infos[i]
    pa.get_default_input_device_info.return_value = {
        "index": next(i for i, (n, _) in enumerate(inputs) if n == default),
        "name": default, "defaultSampleRate": 44100.0}
    return pa


def test_input_signature_names_choice_default_and_offered(monkeypatch):
    """Off Windows no device chosen is the platform default: None."""
    monkeypatch.setattr(sys, "platform", "linux")
    recorder = _recorder()
    recorder.pa = _pa_with([("Speakers", False), ("Mic A", True),
                            ("Mic B", True)], "Mic A")
    recorder.config.mic_device_index = None
    assert recorder.input_signature() == (
        None, "Mic A", frozenset({"Mic A", "Mic B"}))


def test_input_signature_on_windows_names_the_default_it_resolved(
        monkeypatch):
    """On Windows "System default" is resolved to a device, by the OS
    default's name, so the choice in the signature is that device's index
    and not None - which is what tells the daemon the default moved."""
    monkeypatch.setattr(sys, "platform", "win32")
    recorder = _recorder()
    recorder.pa = _pa_with([("Speakers", False), ("Mic A", True),
                            ("Mic B", True)], "Mic A")
    recorder.config.mic_device_index = None
    assert recorder.input_signature() == (
        1, "Mic A", frozenset({"Mic A", "Mic B"}))


def test_input_signature_none_without_audio():
    recorder = _recorder()
    assert recorder.pa is None
    assert recorder.input_signature() is None


def test_drop_warm_stream_releases_the_old_device():
    recorder = _recorder()
    stream = Mock()
    recorder._warm_stream = stream
    recorder.drop_warm_stream()
    assert recorder._warm_stream is None
    stream.close.assert_called_once()


def test_drop_warm_stream_is_a_noop_when_idle():
    recorder = _recorder()
    recorder.drop_warm_stream()  # must not raise with nothing held
    assert recorder._warm_stream is None


# ------------------------------------------------- dead-device fallback
def _live_recorder(pinned=7, rate=48000):
    """A recorder whose only mic is pinned, running hot like the BRIO."""
    from unittest.mock import Mock, patch

    config = Mock()
    config.vad_mode = 2
    config.frame_ms = 30
    config.sample_rate = 16000
    config.mic_device_index = pinned
    config.speedup_audio = 1.0
    with patch("whisper_flow.audio.pyaudio", Mock()):
        recorder = AudioRecorder(config, Mock())
    # The container has no audio stack; keep the (mocked) module present
    # so the per-recording check passes.
    recorder._check_pyaudio = lambda: True
    infos = {7: {"index": 7, "name": "Test Mic",
                 "maxInputChannels": 1, "defaultSampleRate": float(rate),
                 "hostApi": 0}}
    pa = Mock()
    pa.get_device_count.return_value = max(infos) + 1
    pa.get_device_info_by_index.side_effect = lambda i: infos[i]
    pa.get_default_input_device_info.return_value = {
        "index": 30, "name": "default", "defaultSampleRate": 44100.0}
    recorder.pa = pa
    return recorder


def _zero_stream(frames_before_stop, stop_event, samples_per_read=1440):
    """A stream that opens fine and delivers exact digital zeros."""
    from unittest.mock import Mock

    stream = Mock()
    stream.is_active.return_value = True
    calls = {"n": 0}

    def read(n, *a, **k):
        calls["n"] += 1
        if calls["n"] >= frames_before_stop:
            stop_event.set()
        return b"\x00" * (samples_per_read * 2)

    stream.read.side_effect = read
    return stream


def test_all_zero_capture_avoids_the_device():
    import threading

    recorder = _live_recorder()
    stop = threading.Event()
    recorder.pa.open.return_value = _zero_stream(40, stop)
    path = recorder.record_push_to_talk("super+alt", stop_event=stop)
    assert path is not None
    assert recorder._avoid_device == 7
    # Next press resolves to the platform default instead.
    assert recorder._input_device_index() is None


def test_live_capture_keeps_the_pin():
    import threading

    recorder = _live_recorder()
    stop = threading.Event()
    stream = _zero_stream(40, stop)
    loud = (np.zeros(1440, dtype=np.int16) + 2000).tobytes()
    stream.read.side_effect = lambda n, *a, **k: loud
    recorder.pa.open.return_value = stream
    stop_trigger = threading.Timer(0.5, stop.set)
    stop_trigger.start()
    try:
        path = recorder.record_push_to_talk("super+alt", stop_event=stop)
    finally:
        stop_trigger.cancel()
    assert path is not None
    assert recorder._avoid_device is None
    assert recorder._input_device_index() == 7


def test_silence_on_the_default_has_nowhere_to_fall_back():
    recorder = _live_recorder(pinned=None)
    recorder.config.mic_device_index = None
    recorder._last_open_device = (None, "default")
    frames = [b"\x00" * 960 for _ in range(40)]
    recorder._note_capture_result(frames, 2.0)
    assert recorder._avoid_device is None


def test_silence_on_the_default_still_drops_the_warm_stream():
    """The default is never avoided, but its stream is not kept either.

    A stream that delivered a whole utterance of exact zeros - a WASAPI
    client Windows stopped feeding, a communications stream left over
    from before a device change - reads back fine next time and hands
    out the same zeros. Held warm (the Windows default), it would be
    handed to every later press until the app restarted.
    """
    from unittest.mock import Mock

    recorder = _live_recorder(pinned=None)
    recorder.config.mic_device_index = None
    recorder._last_open_device = (None, "default")
    stream = Mock()
    recorder._warm_stream = stream
    frames = [b"\x00" * 960 for _ in range(40)]
    recorder._note_capture_result(frames, 2.0)
    assert recorder._avoid_device is None
    assert recorder._warm_stream is None
    stream.close.assert_called_once()


def test_a_stream_that_goes_silent_mid_recording_is_opened_again():
    """Zeros are not a read error, so the read-error reopen never fires.

    WASAPI hands out silent packets for a stream it has stopped feeding,
    and the recording would collect zeros until the key came up. Two
    seconds of uninterrupted exact zeros reopens the microphone, and
    what is said after that is captured.
    """
    import threading

    recorder = _live_recorder()
    stop = threading.Event()
    dead = _zero_stream(200, stop)
    heard = []
    loud = (np.zeros(1440, dtype=np.int16) + 2000).tobytes()

    def read_loud(n, *a, **k):
        heard.append(n)
        if len(heard) >= 5:
            stop.set()
        return loud

    live = Mock()
    live.is_active.return_value = True
    live.read.side_effect = read_loud
    recorder.pa.open.side_effect = [dead, live]
    path = recorder.record_push_to_talk("super+alt", stop_event=stop)
    assert path is not None
    assert recorder.pa.open.call_count == 2
    assert heard                        # the reopened stream was read
    assert recorder._avoid_device is None


def test_a_stream_handing_back_dither_is_not_alive_either():
    """A dead stream need not be bit-exact zeros to be dead.

    One stray sample per frame - dither, a quantised nothing - made
    `any(buf)` read as a live microphone, so the stream was never
    reopened mid-recording, never dropped afterwards, and held warm
    for the next press. Digital silence is the mean-absolute test the
    cold-open cut already uses.
    """
    import threading

    recorder = _live_recorder(rate=16000)
    stop = threading.Event()
    near = np.zeros(480, dtype=np.int16)
    near[0] = 20                            # peak 20, mean 0.04
    dead = Mock()
    dead.is_active.return_value = True
    reads = {"n": 0}

    def read_dead(n, *a, **k):
        reads["n"] += 1
        if reads["n"] >= 200:               # so a failure here still ends
            stop.set()
        return near.tobytes()

    dead.read.side_effect = read_dead
    heard = []
    loud = (np.zeros(480, dtype=np.int16) + 2000).tobytes()

    def read_loud(n, *a, **k):
        heard.append(n)
        if len(heard) >= 5:
            stop.set()
        return loud

    live = Mock()
    live.is_active.return_value = True
    live.read.side_effect = read_loud
    recorder.pa.open.side_effect = [dead, live]
    path = recorder.record_push_to_talk("super+alt", stop_event=stop)
    assert path is not None
    assert recorder.pa.open.call_count == 2
    assert heard


def test_a_capture_under_the_dead_peak_drops_the_stream_but_keeps_the_device():
    """Peak 10 for a whole utterance is a dead stream, not a quiet room:
    Boost voice calls anything under DEAD_PEAK a muted or dead input,
    and the recording log calls it SILENT. It must not be held warm -
    but the device is not avoided either, where exact zeros would
    avoid it: a very quiet room can read this low, and only the
    stream, not the microphone, has proved anything.
    """
    from unittest.mock import Mock

    frames = [(np.zeros(480, dtype=np.int16) + 10).tobytes()
              for _ in range(40)]
    recorder = _live_recorder()
    recorder._last_open_device = (7, "Test Mic")
    stream = Mock()
    recorder._warm_stream = stream
    recorder._note_capture_result(frames, 2.0)
    assert recorder._avoid_device is None   # the device is not avoided
    assert recorder._warm_stream is None    # but its stream is not kept
    stream.close.assert_called_once()
    # And a hiss does not forgive a device avoided for exact zeros.
    recorder = _live_recorder()
    recorder._last_open_device = (7, "Test Mic")
    recorder._avoid_device = 7
    recorder._warm_stream = Mock()
    recorder._note_capture_result(frames, 2.0)
    assert recorder._avoid_device == 7
    assert recorder._warm_stream is None


def test_a_muted_microphone_is_not_reopened_for_a_whole_recording():
    """Exact zeros with no recovery: the reopen budget is spent, then
    the recording carries on rather than reopening until the key is up."""
    import threading

    from whisper_flow.audio import MAX_REOPENS

    recorder = _live_recorder()
    stop = threading.Event()
    recorder.pa.open.side_effect = [
        _zero_stream(300, stop) for _ in range(MAX_REOPENS + 2)]
    path = recorder.record_push_to_talk("super+alt", stop_event=stop)
    assert path is not None
    assert recorder.pa.open.call_count == 1 + MAX_REOPENS


def test_short_silence_does_not_count():
    recorder = _live_recorder()
    recorder._last_open_device = (7, "Test Mic")
    frames = [b"\x00" * 960 for _ in range(10)]
    recorder._note_capture_result(frames, 0.3)
    assert recorder._avoid_device is None


@pytest.mark.parametrize(("heard_on", "avoided_for", "forgiven"), [
    (7, 1.0, True),                     # it gave sound itself
    (30, 1.0, False),                   # a stand-in did: proves nothing
    (30, 3600.0, True),                 # long enough ago to try it again
])
def test_when_a_muted_microphone_is_tried_again(heard_on, avoided_for, forgiven):
    import time
    recorder = _live_recorder()
    recorder._avoid_device = 7
    recorder._avoided_at = time.monotonic() - avoided_for
    recorder._last_open_device = (heard_on, "mic")
    frames = [(np.zeros(480, dtype=np.int16) + 500).tobytes()
              for _ in range(40)]
    recorder._note_capture_result(frames, 2.0)
    assert (recorder._avoid_device is None) is forgiven
    assert (recorder._input_device_index() == 7) is forgiven


def test_alsa_plugin_pcms_are_not_listed_as_microphones():
    """PortAudio enumerates lavrate/pulse/default as capture devices.

    They are not microphones. Selecting one is why the Linux settings
    Test sat at zero while the desktop default source was a real USB
    mic PipeWire already held.
    """
    for name in ("default", "sysdefault", "pulse", "pipewire", "lavrate",
                 "samplerate", "speexrate", "speex", "upmix", "vdownmix"):
        assert capture_name_listed(name, "ALSA") is False, name
        assert capture_name_listed(name, "") is False, name
    assert capture_name_listed("surround51", "ALSA") is False
    assert capture_name_listed(
        "HDA Intel PCH: ALC1220 Analog (hw:0,0)", "ALSA") is True
    assert capture_name_listed("Logitech BRIO: USB Audio (hw:2,0)", "ALSA")
    # Windows names must not be filtered by the ALSA plugin list.
    assert capture_name_listed("default", "WASAPI") is True
    assert capture_name_listed("Headset", "MME") is True


def test_opens_name_the_device_and_rate():
    recorder = _live_recorder()
    recorder.pa.open.return_value = Mock()
    logged = []
    import whisper_flow.audio as audio_module
    from unittest.mock import patch
    with patch.object(audio_module, "log", logged.append):
        recorder._open_input_stream(480)
    line = " ".join(str(x) for x in logged)
    assert "Test Mic" in line and "48000Hz" in line


# ------------------------------------------------- hardware rescans
class _Machine:
    """The microphones actually plugged in, whatever PortAudio last saw."""

    def __init__(self, names, default):
        self.names, self.default = list(names), default


def _portaudio(machine):
    """A PyAudio class that behaves like the real one about scanning.

    Pa_Initialize is one per process and reference-counted: only the first
    instance scans the hardware, every later one shares that scan, and a new
    scan happens only after every instance has been terminated. A plain Mock
    per instance cannot show that, and is why a rescan that never saw
    anything passed its tests.
    """
    shared = {"count": 0, "scan": None}

    class PyAudio:
        def __init__(self):
            if shared["count"] == 0:
                shared["scan"] = (list(machine.names), machine.default)
            shared["count"] += 1
            self.alive = True

        def terminate(self):
            if self.alive:
                self.alive = False
                shared["count"] -= 1

        def _scan(self):
            assert self.alive, "used after terminate()"
            return shared["scan"]

        def get_device_count(self):
            return len(self._scan()[0])

        def get_device_info_by_index(self, i):
            return {"index": i, "name": self._scan()[0][i],
                    "maxInputChannels": 1, "defaultSampleRate": 44100.0,
                    "hostApi": 0}

        def get_default_input_device_info(self):
            names, default = self._scan()
            return {"index": names.index(default), "name": default,
                    "defaultSampleRate": 44100.0}

    module = Mock(paInt16=8)
    module.PyAudio = PyAudio
    return module, shared


def _recorders_on(fake, count=3):
    """`count` recorders sharing one process's PortAudio, as the daemon's do."""
    recorders = []
    for _ in range(count):
        recorder = _recorder()
        recorder.pa = fake.PyAudio()
        recorders.append(recorder)
    return recorders


def test_a_rescan_sees_a_microphone_unplugged_since_startup(monkeypatch):
    import whisper_flow.audio as audio_module

    monkeypatch.setattr(sys, "platform", "linux")
    machine = _Machine(["Headset", "Laptop mic"], "Headset")
    fake, _ = _portaudio(machine)
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorders = _recorders_on(fake)
    assert recorders[0].input_signature()[1] == "Headset"

    machine.names, machine.default = ["Laptop mic"], "Laptop mic"
    # What the old per-recorder rescan did: a fresh instance beside the
    # live ones. It shares their scan, so the headset is still "there".
    probe = fake.PyAudio()
    assert probe.get_default_input_device_info()["name"] == "Headset"
    probe.terminate()

    assert audio_module.rescan_capture_hardware(recorders) is True
    for recorder in recorders:
        signature = recorder.input_signature()
        assert signature[1] == "Laptop mic", signature
        assert signature[2] == frozenset({"Laptop mic"})


def test_a_rescan_drops_warm_streams_bound_to_the_old_scan(monkeypatch):
    import whisper_flow.audio as audio_module

    fake, shared = _portaudio(_Machine(["Mic A"], "Mic A"))
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorders = _recorders_on(fake, 2)
    old = [r.pa for r in recorders]
    stream = Mock()
    recorders[0]._warm_stream = stream
    assert audio_module.rescan_capture_hardware(recorders) is True
    assert recorders[0]._warm_stream is None
    stream.close.assert_called_once()
    assert not any(pa.alive for pa in old)
    assert shared["count"] == 2
    assert all(r._devices_logged is False for r in recorders)


def test_a_rescan_counts_a_shared_recorder_once(monkeypatch):
    import whisper_flow.audio as audio_module

    fake, shared = _portaudio(_Machine(["Mic A"], "Mic A"))
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorder = _recorders_on(fake, 1)[0]
    assert audio_module.rescan_capture_hardware(
        [recorder, recorder, None]) is True
    assert shared["count"] == 1


def test_a_rescan_waits_while_any_recorder_is_capturing(monkeypatch):
    import whisper_flow.audio as audio_module

    fake, _ = _portaudio(_Machine(["Mic A"], "Mic A"))
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorders = _recorders_on(fake, 2)
    before = [r.pa for r in recorders]
    recorders[1]._capturing = True
    assert audio_module.rescan_capture_hardware(recorders) is False
    assert [r.pa for r in recorders] == before
    assert all(pa.alive for pa in before)


def test_a_rescan_that_cannot_restart_audio_leaves_it_for_the_next_press(
        monkeypatch):
    import whisper_flow.audio as audio_module

    fake, _ = _portaudio(_Machine(["Mic A"], "Mic A"))
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorder = _recorders_on(fake, 1)[0]
    broken = Mock(paInt16=8)
    broken.PyAudio.side_effect = OSError("no audio")
    monkeypatch.setattr(audio_module, "pyaudio", broken)
    assert audio_module.rescan_capture_hardware([recorder]) is False
    # None, which _check_pyaudio retries (and reports) on the next press.
    assert recorder.pa is None


class _Key:
    def __init__(self, values=(), children=None):
        self.values = list(values)
        self.children = dict(children or {})

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def _registry(endpoints):
    """A winreg stand-in holding MMDevices\\Audio\\Capture."""
    import whisper_flow.audio as audio_module

    root = _Key(children={
        guid: _Key(values=values) for guid, values in endpoints.items()})
    reg = Mock()
    reg.HKEY_LOCAL_MACHINE = "HKLM"

    def open_key(parent, path):
        if parent == "HKLM":
            if path != audio_module.CAPTURE_ENDPOINTS_KEY:
                raise OSError("no such key")
            return root
        return parent.children[path]

    def enum_key(key, index):
        names = sorted(key.children)
        if index >= len(names):
            raise OSError("no more")
        return names[index]

    def enum_value(key, index):
        if index >= len(key.values):
            raise OSError("no more")
        name, data = key.values[index]
        return name, data, 3

    reg.OpenKey.side_effect = open_key
    reg.EnumKey.side_effect = enum_key
    reg.EnumValue.side_effect = enum_value
    return reg


def test_the_endpoint_fingerprint_moves_when_a_microphone_is_unplugged():
    from whisper_flow.audio import capture_endpoints_fingerprint

    plugged = {"{a}": [("DeviceState", 1), ("Role:0", b"\x01"),
                       ("Level:0", 5)],
               "{b}": [("DeviceState", 1), ("Role:0", b"\x00")]}
    before = capture_endpoints_fingerprint(_registry(plugged))
    assert before is not None
    plugged["{a}"][0] = ("DeviceState", 8)          # unplugged
    assert capture_endpoints_fingerprint(_registry(plugged)) != before


def test_the_endpoint_fingerprint_moves_when_the_default_changes():
    from whisper_flow.audio import capture_endpoints_fingerprint

    endpoints = {"{a}": [("DeviceState", 1), ("Role:0", b"\x01")],
                 "{b}": [("DeviceState", 1), ("Role:0", b"\x00")]}
    before = capture_endpoints_fingerprint(_registry(endpoints))
    endpoints["{b}"][1] = ("Role:0", b"\x02")
    assert capture_endpoints_fingerprint(_registry(endpoints)) != before


def test_the_endpoint_fingerprint_ignores_volume():
    """A level change is not new hardware; it must not cost a rescan."""
    from whisper_flow.audio import capture_endpoints_fingerprint

    endpoints = {"{a}": [("DeviceState", 1), ("Level:0", 5)]}
    before = capture_endpoints_fingerprint(_registry(endpoints))
    endpoints["{a}"][1] = ("Level:0", 9)
    assert capture_endpoints_fingerprint(_registry(endpoints)) == before


@pytest.mark.skipif(sys.platform != "win32", reason="the Windows registry")
def test_the_endpoint_fingerprint_reads_this_machine():
    from whisper_flow.audio import capture_endpoints_fingerprint

    first = capture_endpoints_fingerprint()
    assert first is None or isinstance(first, tuple)
    assert capture_endpoints_fingerprint() == first


def test_the_endpoint_fingerprint_is_none_when_unreadable():
    from whisper_flow.audio import capture_endpoints_fingerprint

    reg = Mock()
    reg.OpenKey.side_effect = OSError("denied")
    assert capture_endpoints_fingerprint(reg) is None


# ------------------------------------------------------------- long-form
def _speech_clip(seconds=3.0, rate=16000, frame=480):
    """Room tone, a burst of voiced-looking signal, room tone again."""
    rng = np.random.default_rng(7)
    n = int(rate * seconds)
    tt = np.arange(n) / rate
    audio = rng.normal(0, 25, n)
    span = (tt >= 0.8) & (tt < seconds - 0.8)
    audio[span] += (np.sin(2 * np.pi * 220 * tt[span]) * 2500
                    + np.sin(2 * np.pi * 1300 * tt[span]) * 900)
    audio = np.clip(audio, -32768, 32767).astype(np.int16)
    return [audio[i:i + frame].tobytes()
            for i in range(0, n - frame + 1, frame)]


def test_a_live_pass_is_conditioned_exactly_like_the_closing_one(tmp_path):
    """They were conditioned differently - live ran the full enhance() whenever
    it judged the room noisy, the closing pass a plain boost - so a word typed
    from one could not be the word the other heard."""
    import wave

    recorder = _recorder()
    recorder.config.smart_voice_amplification = True
    recorder.config.trim_silence = True
    recorder.config.speedup_audio = 1.0
    recorder.config.config_dir = tmp_path
    frames = _speech_clip()

    live = b"".join(recorder.prepare_frames(frames))
    out = tmp_path / "closing.wav"
    recorder._save_wav_file(str(out), frames)
    with wave.open(str(out), "rb") as wf:
        closing = wf.readframes(wf.getnframes())
    assert live == closing


def test_live_conditioning_never_runs_the_aggressive_rescue(monkeypatch):
    """The rescue path latched from the first second of audio and stayed on, so
    the beginning was conditioned differently from pass to pass."""
    from whisper_flow import denoise

    recorder = _recorder()
    recorder.config.smart_voice_amplification = True
    recorder.config.trim_silence = True
    called = []
    monkeypatch.setattr(denoise, "enhance",
                        lambda *a, **k: called.append(1) or a[0])
    recorder.prepare_frames(_speech_clip())
    assert called == []
    assert recorder._rescue_latched is False


def test_live_conditioning_is_cheap_on_long_audio():
    """Nothing in it grows with the room: a high-pass and a peak, and the trim,
    on the whole prefix every pass."""
    import time

    recorder = _recorder()
    recorder.config.smart_voice_amplification = True
    recorder.config.trim_silence = True
    frames = _speech_clip(seconds=90.0)
    started = time.monotonic()
    recorder.prepare_frames(frames)
    assert time.monotonic() - started < 2.0


def test_push_to_talk_stops_at_the_max_duration():
    """A held key must not record past the configured maximum into
    lengths the transcription worker refuses, losing the whole take."""
    import threading

    recorder = _live_recorder()
    recorder.config.max_recording_duration = 300.0
    stream = Mock()
    stream.is_active.return_value = True
    loud = (np.zeros(1440, dtype=np.int16) + 2000).tobytes()
    stream.read.side_effect = lambda n, *a, **k: loud
    recorder.pa.open.return_value = stream
    try:
        path = recorder.record_push_to_talk(
            "super+alt", stop_event=threading.Event(), max_duration=0.2)
    finally:
        _cancel_warm_timer(recorder)
    assert path is not None


def test_a_soft_onset_on_an_open_stream_keeps_its_room_tone_lead_in(monkeypatch):
    """The microphone is held hot, so there is no warm-up to cut, and a quiet
    opening consonant used to be sheared off flush against the first loud
    frame."""
    import numpy as np
    from unittest.mock import Mock

    from whisper_flow.audio import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.config = Mock(sample_rate=16000, frame_ms=30)
    n = 480

    def frame(level):
        return (np.ones(n, dtype=np.int16) * level).tobytes()

    frames = [frame(0)] * 4 + [frame(12)] * 5 + [frame(900)] * 3
    kept = rec._skip_cold_open_silence(frames)
    # The five room-tone frames before the loud one stay; the zeros go.
    assert len(kept) == 5 + 3
    assert kept[0] == frame(12)


def test_digital_silence_before_the_signal_is_still_cut(monkeypatch):
    import numpy as np
    from unittest.mock import Mock

    from whisper_flow.audio import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.config = Mock(sample_rate=16000, frame_ms=30)

    def frame(level):
        return (np.ones(480, dtype=np.int16) * level).tobytes()

    kept = rec._skip_cold_open_silence([frame(0)] * 6 + [frame(900)] * 2)
    assert kept == [frame(900)] * 2


def test_a_microphone_that_goes_away_mid_dictation_is_opened_again(monkeypatch):
    """Sleep and resume, a Bluetooth mic reconnecting: WASAPI invalidates the
    stream and it never reads again. The recording retried the dead stream
    until it gave up, and what was said was lost."""
    import threading

    import whisper_flow.audio as audio_module

    monkeypatch.setattr(audio_module, "READ_ERROR_PAUSE_S", 0)
    recorder = _live_recorder(rate=16000)
    recorder.config.max_recording_duration = 300.0
    recorder.config.trim_silence = False
    recorder.config.smart_voice_amplification = False
    loud = (np.zeros(480, dtype=np.int16) + 2000).tobytes()
    reads = {"dead": 0, "fresh": 0}

    dead = Mock()
    dead.is_active.return_value = True

    def dead_read(n, *a, **k):
        reads["dead"] += 1
        if reads["dead"] > 5:
            raise OSError("[Errno -9999] Unanticipated host error")
        return loud

    dead.read.side_effect = dead_read
    stop = threading.Event()
    fresh = Mock()
    fresh.is_active.return_value = True

    def fresh_read(n, *a, **k):
        reads["fresh"] += 1
        if reads["fresh"] >= 20:
            stop.set()
        return loud

    fresh.read.side_effect = fresh_read
    recorder.pa.open.side_effect = [dead, fresh, Mock()]
    try:
        path = recorder.record_push_to_talk(
            "super+alt", stop_event=stop, max_duration=5)
    finally:
        _cancel_warm_timer(recorder)
    assert path is not None
    dead.close.assert_called()
    assert reads["fresh"] >= 20                   # carried on, on the new one
    import wave
    with wave.open(path) as wf:
        assert wf.getnframes() >= 480 * 24       # before and after the loss


def test_a_press_during_a_rescan_waits_for_the_rebuilt_audio_system(monkeypatch):
    """The rescan checked nobody was capturing, then spent tens of ms closing
    streams before terminating: a press in that gap opened on None, or on
    an instance being torn down."""
    import threading
    import time

    import whisper_flow.audio as audio_module

    monkeypatch.setattr(sys, "platform", "linux")
    machine = _Machine(["Headset"], "Headset")
    fake, _ = _portaudio(machine)
    monkeypatch.setattr(audio_module, "pyaudio", fake)
    recorder = _recorders_on(fake, count=1)[0]
    in_rescan = threading.Event()
    slow_drop = recorder.drop_warm_stream

    def drop():
        in_rescan.set()
        time.sleep(0.2)
        slow_drop()

    recorder.drop_warm_stream = drop
    seen = []
    recorder._record_push_to_talk = lambda *a, **k: seen.append(recorder.pa)
    rescan = threading.Thread(
        target=audio_module.rescan_capture_hardware, args=([recorder],))
    rescan.start()
    in_rescan.wait(2)
    recorder.record_push_to_talk("super")       # the press, mid-rescan
    rescan.join(2)
    assert seen and seen[0] is not None
    assert seen[0] is recorder.pa              # the rebuilt one


# ------------------------------------------------- auto-stop and a whisper
def _auto_stop_on(levels, monkeypatch, boost=True, playing=False):
    """Run auto-stop over frames of noise at `levels` (RMS, one per 30ms
    frame), on a clock that moves one frame per read."""
    import threading
    import types

    import whisper_flow.audio as audio_module

    clock = {"t": 1000.0}

    class _Time:
        def __getattr__(self, name):
            import time as real
            return getattr(real, name)

        def monotonic(self):
            return clock["t"]

    monkeypatch.setattr(audio_module, "time", _Time())
    recorder = _live_recorder(rate=16000)
    recorder.config.max_recording_duration = 60.0
    recorder.config.trim_silence = False
    recorder.config.smart_voice_amplification = boost
    recorder.config.echo_cancellation = False
    recorder.config.config_dir = None
    rng = np.random.default_rng(5)
    frames = [rng.normal(0, level, 480).astype(np.int16).tobytes()
              for level in levels]
    reads = {"n": 0}
    stream = Mock()
    stream.is_active.return_value = True

    def read(n, *a, **k):
        clock["t"] += 0.03
        i = reads["n"]
        reads["n"] += 1
        return frames[min(i, len(frames) - 1)]

    stream.read.side_effect = read
    recorder.pa.open.return_value = stream
    if playing:
        session = types.SimpleNamespace(
            playing=True, feed=lambda buf, t: [buf], flush=lambda: [],
            close=lambda: None)
        recorder._start_echo = lambda chunk, stream: session
    recorder._save_wav_file = lambda path, frames: None
    # What webrtcvad makes of a whisper: nothing. (Real webrtcvad hears
    # speech in synthetic noise, which is not the case being tested.)
    deaf = Mock()
    deaf.is_speech.return_value = False
    recorder._new_vad = lambda: deaf
    try:
        path = recorder.record_until_silence(
            1.0, stop_event=threading.Event(), max_duration=20.0)
    finally:
        _cancel_warm_timer(recorder)
    return path, reads["n"]


WHISPERED = [10.0] * 20 + [40.0] * 50 + [10.0] * 400


def test_auto_stop_hears_a_whisper_through_to_its_end(monkeypatch):
    """webrtcvad does not hear a whisper, so a whispered dictation was
    dropped as "no voice heard" - or stopped in its middle."""
    path, reads = _auto_stop_on(WHISPERED, monkeypatch)
    assert path is not None
    # It ran to the whisper's end plus the second of silence, and stopped.
    assert 70 + 30 <= reads < 70 + 45


def test_without_boost_auto_stop_listens_as_before(monkeypatch):
    path, _ = _auto_stop_on(WHISPERED, monkeypatch, boost=False)
    assert path is None                 # the detector heard no voice


def test_what_the_speakers_leave_behind_is_not_a_whisper(monkeypatch):
    path, _ = _auto_stop_on(WHISPERED, monkeypatch, playing=True)
    assert path is None


def test_the_room_gate_wants_a_run_over_the_room():
    from whisper_flow.audio import RoomGate

    rng = np.random.default_rng(9)

    def frame(level):
        return rng.normal(0, level, 480).astype(np.int16).tobytes()

    gate = RoomGate(1000 / 30)
    assert not any(gate.update(frame(10)) for _ in range(40))   # the room
    assert not gate.update(frame(3000))                        # a click
    assert not any(gate.update(frame(10)) for _ in range(5))
    heard = [gate.update(frame(40)) for _ in range(5)]
    assert heard[:2] == [False, False] and all(heard[2:])
