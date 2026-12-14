"""Getting the microphone live quickly after the hotkey.

Opening the capture stream is the whole delay between pressing the hotkey
and being able to speak. Two things reduce it: not using PortAudio's default
host API on Windows, which is MME and dates from 1991, and not reopening the
stream for every recording.
"""

import sys
from unittest.mock import Mock

import pytest

from whisper_flow.audio import MIC_KEEP_WARM_SECONDS, AudioRecorder


@pytest.fixture
def recorder():
    rec = AudioRecorder.__new__(AudioRecorder)     # no real audio system
    rec.config = Mock(mic_device_index=None, sample_rate=16000, frame_ms=30)
    rec.pa = Mock()
    rec._warm_stream = None
    rec._warm_chunk = None
    rec._devices_logged = True          # not under test here
    rec._warm_timer = None
    rec._warm_device = None
    rec._last_open_device = None
    rec._avoid_device = None
    import threading
    rec._stream_lock = threading.Lock()
    return rec


# ------------------------------------------------------------ device choice
def test_idle_device_probes_do_not_fill_the_report_with_rate_messages(recorder, monkeypatch):
    messages = []
    monkeypatch.setattr("whisper_flow.audio.log", messages.append)
    recorder.pa.get_device_info_by_index.return_value = {"name": "Laptop Mic"}
    for _ in range(100):
        recorder._log_device_choice(15, 48000)
    assert len(messages) == 1
    assert "Laptop Mic" in messages[0] and "48000Hz" in messages[0]
    recorder._log_device_choice(16, 48000)
    assert len(messages) == 2


def test_an_explicit_supported_device_wins(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.config.mic_device_index = 7
    recorder.pa.get_device_count.return_value = 8
    recorder.pa.get_device_info_by_index.return_value = {
        "name": "Headset", "hostApi": 2, "maxInputChannels": 1}
    recorder.pa.get_host_api_info_by_index.return_value = {
        "name": "Windows WASAPI"}
    assert recorder._input_device_index() == 7


def test_the_default_device_is_used_off_windows(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert recorder._input_device_index() is None


def test_windows_picks_wasapi_over_the_default_host_api(recorder, monkeypatch):
    """PortAudio lists MME first, so the unqualified default is the slow one."""
    monkeypatch.setattr(sys, "platform", "win32")
    apis = [
        {"name": "MME", "defaultInputDevice": 0},
        {"name": "Windows DirectSound", "defaultInputDevice": 1},
        {"name": "Windows WASAPI", "defaultInputDevice": 4},
        {"name": "Windows WDM-KS", "defaultInputDevice": 5},
    ]
    recorder.pa.get_host_api_count.return_value = len(apis)
    recorder.pa.get_host_api_info_by_index.side_effect = lambda i: apis[i]
    assert recorder._input_device_index() == 4


def test_a_missing_wasapi_falls_back_rather_than_failing(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.pa.get_host_api_count.return_value = 1
    recorder.pa.get_host_api_info_by_index.return_value = {
        "name": "MME", "defaultInputDevice": 0}
    assert recorder._input_device_index() is None


def test_a_wasapi_host_with_no_input_device_is_skipped(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.pa.get_host_api_count.return_value = 1
    recorder.pa.get_host_api_info_by_index.return_value = {
        "name": "Windows WASAPI", "defaultInputDevice": -1}
    assert recorder._input_device_index() is None


def test_a_broken_host_api_query_does_not_stop_recording(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.pa.get_host_api_count.side_effect = OSError("portaudio confused")
    assert recorder._input_device_index() is None


# ------------------------------------------------------------------ priming
@pytest.fixture
def primable(recorder, monkeypatch):
    """A recorder that can open a stream, with the audio library stubbed."""
    import threading

    import whisper_flow.audio as audio_module

    monkeypatch.setattr(audio_module, "pyaudio", Mock(paInt16=8))
    monkeypatch.setattr(sys, "platform", "linux")
    recorder._capture_rate = 16000
    recorder._stream_lock = threading.Lock()
    recorder.pa.get_default_input_device_info.return_value = {
        "index": 0, "name": "Mic", "defaultSampleRate": 16000}
    recorder.pa.get_device_count.return_value = 0
    return recorder


def test_priming_opens_the_stream_without_starting_it(primable):
    """The cold cost is activating the endpoint. An unstarted stream pays it
    without capturing, so the microphone indicator stays dark at login."""
    stream = Mock()
    primable.pa.open.return_value = stream
    primable.prime()
    assert primable.pa.open.call_args.kwargs["start"] is False
    stream.close.assert_called_once()


def test_a_real_open_does_not_ask_for_an_unstarted_stream(primable):
    primable.pa.open.return_value = Mock()
    primable._open_input_stream(480)
    assert "start" not in primable.pa.open.call_args.kwargs


def test_priming_leaves_nothing_held_and_nothing_warm(primable):
    primable.pa.open.return_value = Mock()
    primable.prime()
    assert primable._warm_stream is None
    assert primable._warm_timer is None


def test_priming_defers_to_a_recording_that_got_there_first(primable):
    primable._warm_stream = Mock()
    primable.prime()
    primable.pa.open.assert_not_called()


def test_priming_failure_never_escapes(primable, monkeypatch):
    primable.pa.open.side_effect = OSError("endpoint busy")
    messages = []
    monkeypatch.setattr("whisper_flow.audio.log", messages.append)
    primable.prime()                     # must not raise
    assert any("could not prime" in m for m in messages)


def test_priming_without_an_audio_system_is_a_no_op(primable):
    primable.pa = None
    primable.prime()


def test_priming_chooses_the_device_so_the_first_press_does_not(primable):
    """The listing and the format probes were the first press's own work."""
    primable._devices_logged = False
    primable.pa.open.return_value = Mock()
    primable.prime()
    assert primable._devices_logged is True


# ------------------------------------------------------------- hot microphone
@pytest.fixture
def hot(primable, monkeypatch):
    import whisper_flow.audio as audio_module

    # Held ready on Windows, where the same device may be opened by every
    # recorder; elsewhere it is off. The tests exercise the holding itself.
    monkeypatch.setattr(audio_module, "HOT_MIC_ANYWHERE", True)
    primable.config.keep_mic_hot = True
    primable._warm_timer = None
    return primable


def test_a_hot_microphone_is_held_after_priming(hot):
    """The first press then only has to start a stream, not build one."""
    stream = Mock()
    hot.pa.open.return_value = stream
    hot.prime()
    assert hot._warm_stream is stream
    stream.close.assert_not_called()
    assert hot.pa.open.call_args.kwargs["start"] is False


def test_a_hot_microphone_never_arms_the_idle_release(hot):
    hot.pa.open.return_value = Mock()
    hot.prime()
    assert hot._warm_timer is None


def test_the_first_press_starts_the_held_stream_instead_of_opening_one(hot):
    stream = Mock()
    stream.is_active.return_value = False
    hot.pa.open.return_value = stream
    hot.prime()
    hot.pa.open.reset_mock()
    assert hot._open_input_stream(480) is stream
    stream.start_stream.assert_called_once()
    hot.pa.open.assert_not_called()


def test_a_hot_microphone_is_held_again_after_each_recording(hot):
    stream = Mock()
    hot._keep_stream_warm(stream, 480)
    assert hot._warm_stream is stream
    assert hot._warm_timer is None
    stream.stop_stream.assert_called_once()    # held stopped, not capturing


def test_a_cooled_microphone_still_lets_go_after_idle(primable):
    """Off is the old behaviour: released, so the indicator goes dark."""
    primable.config.keep_mic_hot = False
    stream = Mock()
    primable._keep_stream_warm(stream, 480)
    try:
        assert primable._warm_timer is not None
    finally:
        primable._warm_timer.cancel()


def test_a_config_that_is_not_real_never_turns_the_microphone_hot(primable):
    """A stand-in config answers every attribute with something truthy."""
    assert primable._mic_hot() is False


def test_a_dropped_hot_stream_is_closed_and_forgotten(hot):
    stream = Mock()
    hot.pa.open.return_value = stream
    hot.prime()
    hot.drop_warm_stream()
    stream.close.assert_called_once()
    assert hot._warm_stream is None


def test_priming_again_after_a_drop_makes_it_hot_again(hot):
    hot.pa.open.side_effect = [Mock(), Mock()]
    hot.prime()
    first = hot._warm_stream
    hot.drop_warm_stream()
    hot.prime()
    assert hot._warm_stream is not None and hot._warm_stream is not first


def test_a_stream_that_failed_to_read_is_not_kept(hot):
    """Held hot with no idle timer, a broken stream would be handed to every
    later press."""
    stream = Mock()
    stream.read.side_effect = OSError("endpoint invalidated")
    hot._capture_rate = 16000
    hot.config.sample_rate = 16000
    assert hot._read_audio_with_timeout(stream, 480) is None
    hot._keep_stream_warm(stream, 480)
    assert hot._warm_stream is None
    stream.close.assert_called_once()


def test_a_fresh_open_clears_the_failure_of_the_last_one(hot):
    hot._read_failed = True
    hot.pa.open.return_value = Mock()
    hot._open_input_stream(480)
    assert hot._read_failed is False


def test_a_device_that_delivered_only_silence_is_not_held_ready(hot):
    """A warm stream is reused without choosing a device again, so the one
    that just proved dead would be handed to every later press."""
    hot.config.mic_device_index = 7       # a pinned mic, not System default
    stream = Mock()
    hot._warm_stream = stream
    hot._warm_device = (7, "Dead Mic")
    hot._last_open_device = (7, "Dead Mic")
    hot._avoid_device = None
    hot._loudness = lambda frames: (0, 0)
    hot._note_capture_result([b"\x00\x00" * 480], duration_s=3.0)
    assert hot._avoid_device == 7
    assert hot._warm_stream is None


def test_priming_stores_the_stream_before_letting_the_lock_go(hot):
    """A press waiting on the lock must find the stream, not an empty slot to
    open a second cold one in."""
    seen = []
    original = hot._store_warm_locked

    def spy(stream, chunk, device):
        seen.append(hot._stream_lock.locked())
        return original(stream, chunk, device)

    hot._store_warm_locked = spy
    hot.pa.open.return_value = Mock()
    hot.prime()
    assert seen == [True]


# -------------------------------------------------------------- warm stream
def test_a_warm_stream_is_reused_instead_of_reopened(recorder):
    warm = Mock()
    warm.is_active.return_value = False
    recorder._warm_stream, recorder._warm_chunk = warm, 480

    assert recorder._open_input_stream(480) is warm
    warm.start_stream.assert_called_once()
    recorder.pa.open.assert_not_called()
    assert recorder._warm_stream is None      # handed over, not shared


def test_a_stream_of_the_wrong_shape_is_not_reused(recorder):
    warm = Mock()
    recorder._warm_stream, recorder._warm_chunk = warm, 480
    recorder._open_input_stream(960)
    recorder.pa.open.assert_called_once()


def test_an_unusable_warm_stream_is_replaced(recorder):
    warm = Mock()
    warm.is_active.return_value = False
    warm.start_stream.side_effect = OSError("device gone")
    recorder._warm_stream, recorder._warm_chunk = warm, 480

    recorder._open_input_stream(480)
    warm.close.assert_called_once()
    recorder.pa.open.assert_called_once()


def test_a_finished_stream_is_kept_open_for_the_next_recording(recorder):
    stream = Mock()
    recorder._keep_stream_warm(stream, 480)
    try:
        stream.stop_stream.assert_called_once()
        stream.close.assert_not_called()
        assert recorder._warm_stream is stream
        assert recorder._warm_timer.interval == MIC_KEEP_WARM_SECONDS
    finally:
        recorder._warm_timer.cancel()


def test_the_microphone_is_released_when_it_goes_idle(recorder):
    stream = Mock()
    recorder._keep_stream_warm(stream, 480)
    recorder._warm_timer.cancel()
    recorder._release_warm_stream()
    stream.close.assert_called_once()
    assert recorder._warm_stream is None


def test_only_one_stream_is_ever_held(recorder):
    """Two in a row must not leave the first one holding the microphone."""
    first, second = Mock(), Mock()
    recorder._keep_stream_warm(first, 480)
    recorder._keep_stream_warm(second, 480)
    try:
        first.close.assert_called_once()
        assert recorder._warm_stream is second
    finally:
        recorder._warm_timer.cancel()


def test_a_stream_that_will_not_stop_is_closed_outright(recorder):
    stream = Mock()
    stream.stop_stream.side_effect = OSError("already gone")
    recorder._keep_stream_warm(stream, 480)
    stream.close.assert_called_once()
    assert recorder._warm_stream is None


# ------------------------------------------- the device must never break it
def test_a_wasapi_device_that_cannot_do_our_rate_is_still_used(recorder, monkeypatch):
    """It is kept and converted, rather than handed back for MME to take.

    WASAPI shared mode does not resample, so asking a 48kHz array for 16kHz
    fails - and returning None here meant the platform default through MME,
    which delivers the same microphone several times quieter. Measured on an
    AMD array in one room seconds apart: 429 peak through MME at 16kHz,
    1579 at its native 48kHz. That gap is whisper hearing a sentence or
    returning nothing at all.
    """
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.pa.get_host_api_count.return_value = 1
    recorder.pa.get_host_api_info_by_index.return_value = {
        "name": "Windows WASAPI", "defaultInputDevice": 9}
    recorder.pa.is_format_supported.return_value = False
    recorder.pa.get_device_info_by_index.return_value = {
        "defaultSampleRate": 48000.0}
    assert recorder._input_device_index() == 9


def test_audio_is_converted_to_the_rate_whisper_expects(recorder):
    """Whatever the device runs at, what leaves here is 16kHz.

    The frame length has to be exact as well as the rate: webrtcvad takes
    whole 10, 20 or 30ms frames and rejects anything a sample short, so a
    conversion that rounded would silently disable voice detection.
    """
    import numpy as np

    chunk = int(recorder.config.sample_rate * recorder.config.frame_ms / 1000)
    for source in (48000, 44100, 16000):
        frames = recorder._capture_frames(chunk, source)
        assert frames == (chunk if source == recorder.config.sample_rate
                          else round(chunk * source / recorder.config.sample_rate))
        # A tone in, the same tone out, at the right length.
        moment = np.arange(frames) / source
        tone = (np.sin(2 * np.pi * 440 * moment) * 12000).astype(np.int16)
        converted = recorder._resample(tone.tobytes(), source, chunk)
        assert len(converted) == chunk * 2, (
            f"{source}Hz produced {len(converted) // 2} samples, not {chunk}")
        loudest = int(np.abs(np.frombuffer(converted, dtype=np.int16)).max())
        assert loudest > 8000, (
            f"{source}Hz conversion lost the signal (peak {loudest})")


def _convert_stream(recorder, source, freq, seconds=1.0, amplitude=10000):
    """A tone at ``source`` through _resample, chunk by chunk, as capture does."""
    import numpy as np

    chunk = int(recorder.config.sample_rate * recorder.config.frame_ms / 1000)
    frames = recorder._capture_frames(chunk, source)
    total = int(seconds * source) // frames * frames
    moment = np.arange(total) / source
    tone = (np.sin(2 * np.pi * freq * moment) * amplitude).astype(np.int16)
    recorder._reset_resampler()
    out = [np.frombuffer(recorder._resample(tone[i:i + frames].tobytes(),
                                            source, chunk), dtype=np.int16)
           for i in range(0, total, frames)]
    # Past the filter's start-up, which begins from silence.
    return np.concatenate(out).astype(np.float64)[chunk:]


def test_sound_above_8khz_does_not_fold_into_speech(recorder):
    """Issue #26: a sibilant at 12kHz used to come out at 4kHz, 10dB down.

    16kHz audio cannot hold anything above 8kHz; whatever the conversion
    lets through lands mirrored inside the speech band as a tone that was
    never said. Averaging three samples let 10kHz through at -6dB.
    """
    import numpy as np

    for source in (48000, 44100):
        for freq in (10000, 12000, 14000):
            out = _convert_stream(recorder, source, freq)
            level = 20 * np.log10(max(np.sqrt((out ** 2).mean()), 1e-3)
                                  / (10000 / np.sqrt(2)))
            assert level < -60, (
                f"{freq}Hz at {source}Hz came through at {level:.1f}dB")


def test_the_speech_band_comes_through_whole(recorder):
    """Flat where the model listens: the "s"/"f" cues live at 4-7kHz."""
    import numpy as np

    for source in (48000, 44100):
        for freq in (300, 1000, 4000, 6000, 7000):
            out = _convert_stream(recorder, source, freq)
            level = 20 * np.log10(np.sqrt((out ** 2).mean())
                                  / (10000 / np.sqrt(2)))
            assert abs(level) < 0.5, (
                f"{freq}Hz at {source}Hz came out {level:+.2f}dB")
            # And clean: nothing but the tone itself, chunk seams included.
            spectrum = np.abs(np.fft.rfft(out * np.hanning(out.size))) ** 2
            peak = int(np.argmax(spectrum))
            tone = spectrum[max(0, peak - 3):peak + 4].sum()
            junk = 10 * np.log10((spectrum.sum() - tone) / spectrum.sum())
            assert junk < -60, (
                f"{freq}Hz at {source}Hz carried junk at {junk:.1f}dB")


def test_a_new_recording_does_not_start_with_the_last_ones_tail(recorder):
    """The filter's memory is the previous chunk; a new take has none."""
    import numpy as np

    chunk = int(recorder.config.sample_rate * recorder.config.frame_ms / 1000)
    frames = recorder._capture_frames(chunk, 48000)
    loud = (np.ones(frames) * 20000).astype(np.int16).tobytes()
    quiet = np.zeros(frames, dtype=np.int16).tobytes()
    recorder._resample(loud, 48000, chunk)
    recorder._reset_resampler()
    first = np.frombuffer(recorder._resample(quiet, 48000, chunk),
                          dtype=np.int16)
    assert int(np.abs(first).max()) == 0


def test_a_wasapi_device_that_can_do_our_rate_is_used(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.pa.get_host_api_count.return_value = 1
    recorder.pa.get_host_api_info_by_index.return_value = {
        "name": "Windows WASAPI", "defaultInputDevice": 9}
    recorder.pa.is_format_supported.return_value = True
    assert recorder._input_device_index() == 9


def test_picking_a_device_does_not_activate_it(recorder, monkeypatch):
    """Asked on every pick - the idle check included, every two seconds -
    and on WASAPI the question activates an audio client."""
    monkeypatch.setattr(sys, "platform", "win32")
    recorder._use_device(9)
    recorder.pa.is_format_supported.assert_not_called()


def test_a_device_that_will_not_open_falls_back_to_the_default(recorder, monkeypatch):
    """A chosen device must never be why a recording does not happen."""
    monkeypatch.setattr(recorder, "_input_device_index", lambda: 9)
    opened = []

    def fake_open(**kw):
        opened.append(kw["input_device_index"])
        if kw["input_device_index"] is not None:
            raise OSError("[Errno -9997] Invalid sample rate")
        return Mock()

    recorder.pa.open.side_effect = lambda **kw: fake_open(**kw)
    assert recorder._open_input_stream(480) is not None
    # Its other formats first, then the default.
    assert opened[-1] is None and set(opened[:-1]) == {9}


def test_a_microphone_whose_rate_changed_opens_at_its_new_one(recorder, monkeypatch):
    """PortAudio reads the rate once. Switched to 44.1kHz in Sound settings,
    the microphone refused 48kHz, and the fallback was the MME default -
    maybe another microphone, and a quieter path to the same one."""
    monkeypatch.setattr(recorder, "_input_device_index", lambda: 9)
    monkeypatch.setattr(recorder, "_native_rate", lambda device: 48000)
    monkeypatch.setattr(recorder, "_native_channels", lambda device: 2)
    tried = []

    def fake_open(**kw):
        tried.append((kw["input_device_index"], kw["rate"], kw["channels"]))
        if kw["rate"] != 44100:
            raise OSError("[Errno -9997] Invalid sample rate")
        return Mock(spec=["read", "close"])

    recorder.pa.open.side_effect = lambda **kw: fake_open(**kw)
    stream = recorder._open_input_stream(480)
    assert tried[-1] == (9, 44100, 2)
    assert None not in [t[0] for t in tried]
    assert recorder._stream_format(stream) == (44100, 2)


def test_each_stream_is_read_at_the_format_it_was_opened_at(recorder):
    """A prime opening 16kHz mono while a recording opened 48kHz stereo left
    the recording reading its stereo stream as mono."""
    import numpy as np

    stereo = Mock()
    recorder._tag_stream(stereo, 48000, 2)
    recorder._tag_stream(Mock(), 16000, 1)          # someone else's open
    frame = np.zeros((1440, 2), dtype=np.int16)
    frame[:, 0] = 1000
    stereo.read.return_value = frame.tobytes()
    out = recorder._read_audio_with_timeout(stereo, 480)
    stereo.read.assert_called_with(1440, exception_on_overflow=False)
    assert len(out) == 480 * 2


def _wasapi_device(recorder, channels, api="Windows WASAPI"):
    recorder.pa.get_device_info_by_index.side_effect = lambda i: {
        "index": i, "name": "Microphone (USB Audio Device)", "hostApi": 3,
        "maxInputChannels": channels, "defaultSampleRate": 48000.0}
    recorder.pa.get_host_api_info_by_index.side_effect = lambda i: {
        "name": api}


def test_a_stereo_wasapi_mic_is_opened_with_both_channels(recorder, monkeypatch):
    """Issue #26: PortAudio 19.7.0 cannot hand a blocking reader mono.

    Asked for one channel from an endpoint Windows runs in stereo, its
    OpenStream installs a stereo-to-mono mixer that ReadStream never
    calls, and the interleaved samples come back as one half-speed,
    chopped-up channel at a normal level - nonsense to every model. The
    device's own channel count keeps that mixer out of the picture.
    """
    import whisper_flow.audio as audio_module

    monkeypatch.setattr(audio_module, "pyaudio", Mock(paInt16=8))
    monkeypatch.setattr(recorder, "_input_device_index", lambda: 23)
    _wasapi_device(recorder, 2)
    recorder.pa.open.return_value = Mock()
    recorder._open_input_stream(480)
    assert recorder.pa.open.call_args.kwargs["channels"] == 2
    assert recorder._capture_channels == 2


def test_other_capture_apis_keep_asking_for_mono(recorder, monkeypatch):
    """MME and ALSA convert to mono properly; nothing changes for them."""
    _wasapi_device(recorder, 2, api="MME")
    assert recorder._native_channels(1) == 1
    assert recorder._native_channels(None) == 1


def test_a_stereo_capture_reads_back_as_the_voice_at_its_own_speed(recorder):
    """What leaves the read is one channel, the right length, the same sound."""
    import numpy as np

    recorder._capture_rate = 48000
    recorder._capture_channels = 2
    recorder._reset_resampler()
    chunk = 480
    frames = recorder._capture_frames(chunk, 48000)
    moment = np.arange(frames * 20) / 48000
    voice = (np.sin(2 * np.pi * 220 * moment) * 9000).astype(np.int16)
    stereo = np.repeat(voice, 2)                 # left, right, left, right
    reads = iter(stereo.reshape(20, -1))

    class Stream:
        def read(self, n, exception_on_overflow=False):
            block = next(reads)
            assert block.size == n * 2, "read the frames asked for, both channels"
            return block.tobytes()

    out = np.concatenate([
        np.frombuffer(recorder._read_audio_with_timeout(Stream(), chunk),
                      dtype=np.int16) for _ in range(20)]).astype(float)
    assert out.size == chunk * 20
    # The tone's own pitch survives: 220Hz, not the 110Hz of half speed.
    spectrum = np.abs(np.fft.rfft(out[chunk:] * np.hanning(out.size - chunk)))
    peak_hz = np.argmax(spectrum) * 16000 / (out.size - chunk)
    assert abs(peak_hz - 220) < 5, f"the voice came out at {peak_hz:.0f}Hz"


def test_a_failed_open_does_not_leave_stereo_reads_behind(recorder, monkeypatch):
    """The fallback opens mono; reading it as stereo would halve it again."""
    import whisper_flow.audio as audio_module

    monkeypatch.setattr(audio_module, "pyaudio", Mock(paInt16=8))
    monkeypatch.setattr(recorder, "_input_device_index", lambda: 23)
    _wasapi_device(recorder, 2)

    def fake_open(**kw):
        if kw["input_device_index"] is not None:
            raise OSError("[Errno -9996] Invalid device")
        return Mock()

    recorder.pa.open.side_effect = lambda **kw: fake_open(**kw)
    recorder._open_input_stream(480)
    assert recorder._capture_channels == 1


def test_the_default_device_failing_is_still_reported(recorder, monkeypatch):
    monkeypatch.setattr(recorder, "_input_device_index", lambda: None)
    recorder.pa.open.side_effect = OSError("no audio device at all")
    with pytest.raises(OSError):
        recorder._open_input_stream(480)


# ------------------------------------------------- did the microphone work?
def test_loudness_tells_speech_from_silence():
    """Whisper reporting blank audio is the same message whether the user
    said nothing or the capture device handed us silence. These are
    different problems: one is nothing to fix, the other is the wrong
    device, and the log has to say which."""
    import numpy as np

    speech = [np.random.randint(-9000, 9000, 480, dtype=np.int16).tobytes()
              for _ in range(30)]
    silence = [np.zeros(480, dtype=np.int16).tobytes() for _ in range(30)]

    peak, mean = AudioRecorder._loudness(speech)
    assert peak > 200 and mean > 0

    peak, mean = AudioRecorder._loudness(silence)
    assert peak == 0 and mean == 0


def test_loudness_survives_no_frames_and_bad_data():
    assert AudioRecorder._loudness([]) == (0, 0)
    assert AudioRecorder._loudness([b"\x01"]) == (0, 0)      # odd byte count


def test_a_barely_audible_recording_still_reads_as_silent():
    """A mic that is muted or on the wrong device gives dither, not zeros."""
    import numpy as np

    faint = [np.random.randint(-40, 40, 480, dtype=np.int16).tobytes()
             for _ in range(30)]
    peak, _ = AudioRecorder._loudness(faint)
    assert peak < 200


# ------------------------------------------------------- device visibility
def test_the_devices_are_listed_with_the_chosen_one_marked(recorder, monkeypatch):
    """Silence is nearly always the wrong device, and the log said nothing
    about which device was in use or what else was available."""
    from whisper_flow import logging as wf

    wf.clear_log()
    monkeypatch.setattr(recorder, "_input_device_index", lambda: 2)
    recorder._devices_logged = False
    recorder.pa.get_default_input_device_info.return_value = {
        "index": 0, "name": "Speakers (loopback)", "defaultSampleRate": 44100.0}
    recorder.pa.get_device_count.return_value = 3
    devices = [
        {"name": "Speakers (loopback)", "maxInputChannels": 2,
         "hostApi": 0, "defaultSampleRate": 44100.0},
        {"name": "Headphones", "maxInputChannels": 0,
         "hostApi": 0, "defaultSampleRate": 44100.0},
        {"name": "Blue Yeti", "maxInputChannels": 1,
         "hostApi": 1, "defaultSampleRate": 48000.0},
    ]
    recorder.pa.get_device_info_by_index.side_effect = lambda i: devices[i]
    recorder.pa.get_host_api_info_by_index.side_effect = (
        lambda i: {"name": ["MME", "Windows WASAPI"][i]})

    recorder.log_input_devices()
    logged = wf.recent_log()

    assert "Blue Yeti" in logged and "<- using" in logged
    assert "Speakers (loopback)" in logged        # the default is named too
    assert "Headphones" not in logged             # outputs are not capture


def test_the_device_list_is_logged_once_not_per_recording(recorder, monkeypatch):
    from whisper_flow import logging as wf

    monkeypatch.setattr(recorder, "_input_device_index", lambda: 0)
    recorder._devices_logged = False
    recorder.pa.get_default_input_device_info.return_value = {
        "index": 0, "name": "Mic", "defaultSampleRate": 48000.0}
    recorder.pa.get_device_count.return_value = 0

    wf.clear_log()
    for _ in range(5):
        recorder.log_input_devices()
    assert wf.recent_log().count("default input") == 1


def test_a_failure_to_enumerate_does_not_stop_a_recording(recorder, monkeypatch):
    recorder._devices_logged = False
    recorder.pa.get_default_input_device_info.side_effect = OSError("no devices")
    recorder.log_input_devices()        # must not raise


# ------------------------------------------- the host API can misreport itself
def _reported_machine(recorder, wasapi_default, default_input_name):
    """The device table from a real report, where WASAPI named a WDM-KS device.

    Refusing the bad answer is not enough on its own: falling through lands
    on the platform default, which is MME - the same microphone several
    times quieter, and the whole reason a WASAPI device is wanted.
    """
    MME, DSOUND, WASAPI, WDMKS = 0, 1, 2, 3
    devices = {
        0:  ("Microsoft Sound Mapper - Input", MME, 2),
        1:  ("Microphone (Logi USB Headset)", MME, 1),
        17: ("Microphone (2- Realtek(R) Audio)", WASAPI, 2),
        18: ("Microphone (Logi USB Headset)", WASAPI, 1),
        21: ("Input (btha2dp.sys, MOMENTUM 3)", WDMKS, 2),
        35: ("Microphone (Logi USB Headset)", WDMKS, 1),
    }
    apis = {
        MME:    {"name": "MME", "defaultInputDevice": 0},
        DSOUND: {"name": "Windows DirectSound", "defaultInputDevice": -1},
        WASAPI: {"name": "Windows WASAPI",
                 "defaultInputDevice": wasapi_default},
        WDMKS:  {"name": "Windows WDM-KS", "defaultInputDevice": 21},
    }

    def info(index):
        if index not in devices:
            raise OSError("no such device")
        name, api, channels = devices[index]
        return {"name": name, "hostApi": api, "maxInputChannels": channels,
                "defaultSampleRate": 48000.0}

    recorder.pa.get_host_api_count.return_value = len(apis)
    recorder.pa.get_host_api_info_by_index.side_effect = lambda i: apis[i]
    recorder.pa.get_device_count.return_value = max(devices) + 1
    recorder.pa.get_device_info_by_index.side_effect = info
    recorder.pa.get_default_input_device_info.return_value = {
        "name": default_input_name}
    recorder.pa.is_format_supported.return_value = False
    return devices


def test_a_host_api_naming_another_apis_device_is_replaced_not_abandoned(
        recorder, monkeypatch):
    """WASAPI named device 21, which is WDM-KS - kernel streaming, exclusive
    to whatever already holds the endpoint. It would not open, capture fell
    back to MME, and the recording came back at a peak of 467 out of 32767.
    The right microphone was on the very API that had just misreported it.
    """
    monkeypatch.setattr(sys, "platform", "win32")
    _reported_machine(recorder, wasapi_default=21,
                      default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() == 18


def test_the_replacement_is_the_microphone_windows_was_told_to_use(
        recorder, monkeypatch):
    """Not merely the first input on the API: that is a coin toss between a
    headset and whatever else is plugged in."""
    monkeypatch.setattr(sys, "platform", "win32")
    _reported_machine(recorder, wasapi_default=21,
                      default_input_name="Microphone (2- Realtek(R) Audio)")
    assert recorder._input_device_index() == 17


def test_a_host_api_with_no_default_still_gets_searched(recorder, monkeypatch):
    """-1 is no reason to hand the recording back to MME either."""
    monkeypatch.setattr(sys, "platform", "win32")
    _reported_machine(recorder, wasapi_default=-1,
                      default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() == 18


def test_an_unnameable_default_falls_back_to_the_first_input(
        recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    _reported_machine(recorder, wasapi_default=21, default_input_name="")
    recorder.pa.get_default_input_device_info.side_effect = OSError("no default")
    assert recorder._input_device_index() == 17


def test_rematch_replaces_directsound_and_wdmks_with_wasapi():
    """The dropdown hid those backends; a saved index must not keep using
    them. A saved MME row upgrades too: it is the same microphone through
    the quieter legacy interface, and WASAPI is the one recording uses."""
    from whisper_flow.audio import rematch_capture_index

    devices = [
        (0, "Microsoft Sound Mapper - Input", "MME"),
        (1, "Microphone (Logi USB Headset)", "MME"),
        (2, "Microphone (2- Realtek(R) Audio)", "MME"),
        (12, "Microphone (Logi USB Headset)", "Windows DirectSound"),
        (17, "Microphone (2- Realtek(R) Audio)", "WASAPI"),
        (18, "Microphone (Logi USB Headset)", "WASAPI"),
        (21, "Microphone (Logi USB Headset)", "WDM-KS"),
    ]
    assert rematch_capture_index(12, devices) == 18
    assert rematch_capture_index(21, devices) == 18
    assert rematch_capture_index(18, devices) == 18
    assert rematch_capture_index(1, devices) == 18
    assert rematch_capture_index(99, devices) is None


# ------------------------------------------------- one mic, listed once
def test_one_physical_microphone_is_listed_once_on_its_best_api():
    """One mic, four PortAudio rows: the list a person picks from holds it
    once, on WASAPI - the modern path - and never on MME, DirectSound or
    WDM-KS beside it. Nobody should have to know what those names mean."""
    from whisper_flow.audio import physical_capture_devices

    devices = [
        (0, "Microsoft Sound Mapper - Input", "MME"),
        (1, "Microphone (Logi USB Headset)", "MME"),
        (2, "Microphone (2- Realtek(R) Audio", "MME"),
        (12, "Microphone (Logi USB Headset)", "Windows DirectSound"),
        (17, "Microphone (2- Realtek(R) Audio)", "WASAPI"),
        (18, "Microphone (Logi USB Headset)", "WASAPI"),
        (21, "Microphone (Logi USB Headset)", "WDM-KS"),
    ]
    physical = physical_capture_devices(devices)
    # No Sound Mapper row either: that is the system default under a
    # name nobody can act on, and the list already has a row for it.
    assert physical == [
        (18, "Microphone (Logi USB Headset)", "WASAPI"),
        (17, "Microphone (2- Realtek(R) Audio)", "WASAPI"),
    ], physical


def test_a_microphone_with_no_wasapi_twin_keeps_its_only_good_row():
    from whisper_flow.audio import physical_capture_devices

    devices = [
        (1, "Microphone (Old USB Mic)", "MME"),
        (4, "Microphone (Old USB Mic)", "Windows DirectSound"),
    ]
    assert physical_capture_devices(devices) == [
        (1, "Microphone (Old USB Mic)", "MME")]


def test_system_default_means_the_microphone_the_os_was_told_to_use(
        recorder, monkeypatch):
    """WASAPI's own default pointed at the Realtek array while Windows was
    told to use the Logi headset. Trusting the API's default over the OS
    default is how 'Default' recorded from something random."""
    monkeypatch.setattr(sys, "platform", "win32")
    _reported_machine(recorder, wasapi_default=17,
                      default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() == 18


def test_a_silent_system_default_mic_is_never_avoided(recorder):
    """The avoidance is for a mic the user pinned and proved dead.

    On System default the same silence means a muted mic: the answer is
    to say so, not to quietly record from a different microphone next
    time. It only became avoidable when the default started opening by
    its real index instead of as the platform default.
    """
    recorder.config.mic_device_index = None
    recorder._last_open_device = (18, "Microphone (Logi USB Headset)")
    recorder._avoid_device = None
    recorder._loudness = lambda frames: (0, 0)
    recorder._note_capture_result([b"\x00\x00" * 480], duration_s=3.0)
    assert recorder._avoid_device is None


def test_the_fallback_never_hands_back_the_avoided_device(
        recorder, monkeypatch):
    """The by-name pick checks the avoidance; the API fallback must too,
    or avoiding a device only moves the choice to a path that re-picks it."""
    monkeypatch.setattr(sys, "platform", "win32")
    recorder._avoid_device = 18
    _reported_machine(recorder, wasapi_default=18,
                      default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() != 18


def test_a_saved_mme_choice_records_through_wasapi_instead(
        recorder, monkeypatch):
    """An old MME pin is the same microphone through a quieter, slower
    interface from 1991. It follows its WASAPI twin, it does not stay."""
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.config.mic_device_index = 1        # the MME Logi row
    _reported_machine(recorder, wasapi_default=18,
                      default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() == 18


def test_a_configured_directsound_device_is_not_opened(
        recorder, monkeypatch):
    """The saved index was 12 on the machine that produced the screenshot:
    DirectSound, labelled '(unsupported - pick WASAPI)'. Opening it is
    what froze Test; recording must take the WASAPI twin instead.
    """
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.config.mic_device_index = 12
    _reported_machine(
        recorder, wasapi_default=21,
        default_input_name="Microphone (Logi USB Headset)")
    # DirectSound row the settings list hid.
    original = recorder.pa.get_device_info_by_index.side_effect

    def info(index):
        if index == 12:
            return {"name": "Microphone (Logi USB Headset)",
                    "hostApi": 1, "maxInputChannels": 1,
                    "defaultSampleRate": 48000.0}
        return original(index)

    recorder.pa.get_device_info_by_index.side_effect = info
    recorder.pa.get_host_api_info_by_index.side_effect = lambda i: {
        0: {"name": "MME", "defaultInputDevice": 0},
        1: {"name": "Windows DirectSound", "defaultInputDevice": -1},
        2: {"name": "Windows WASAPI", "defaultInputDevice": 21},
        3: {"name": "Windows WDM-KS", "defaultInputDevice": 21},
    }[i]
    assert recorder._input_device_index() == 18


def test_a_vanished_configured_device_falls_through_to_wasapi(
        recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.config.mic_device_index = 99
    _reported_machine(
        recorder, wasapi_default=18,
        default_input_name="Microphone (Logi USB Headset)")
    assert recorder._input_device_index() == 18


# ------------------------------------------------- MME truncates device names
def test_the_default_device_matches_across_its_truncated_mme_name():
    """MME cuts names to 31 characters and says nothing about it.

    Straight from a real device list: the same Realtek arrives as
    "Microphone (2- Realtek(R) Audio" through MME and
    "Microphone (2- Realtek(R) Audio)" through WASAPI - the closing bracket
    is the 32nd character. PortAudio reports the default input through MME,
    so matching exactly would miss and fall back to whichever input came
    first, which is the coin toss this is meant to avoid.
    """
    from whisper_flow.audio import _same_device

    mme = "Microphone (2- Realtek(R) Audio"
    wasapi = "Microphone (2- Realtek(R) Audio)"
    assert len(mme) == 31 and mme != wasapi
    assert _same_device(mme, wasapi)
    assert _same_device(wasapi, mme)


def test_short_names_still_have_to_match_each_other():
    """Truncation tolerance must not turn into matching anything."""
    from whisper_flow.audio import _same_device

    assert _same_device("Microphone (Logi USB Headset)",
                        "Microphone (Logi USB Headset)")
    assert not _same_device("Microphone (Logi USB Headset)",
                            "Microphone (2- Realtek(R) Audio)")
    assert not _same_device("", "Microphone (Logi USB Headset)")
    assert not _same_device("Microphone (Logi USB Headset)", "")


def test_a_truncated_default_still_finds_its_wasapi_twin(recorder, monkeypatch):
    """The end-to-end version of the above, through device selection."""
    monkeypatch.setattr(sys, "platform", "win32")
    MME, DSOUND, WASAPI, WDMKS = 0, 1, 2, 3
    devices = {
        1:  ("Microphone (Logi USB Headset)", MME, 1),
        # MME's spelling of device 17, cut at 31 characters.
        2:  ("Microphone (2- Realtek(R) Audio", MME, 2),
        17: ("Microphone (2- Realtek(R) Audio)", WASAPI, 2),
        18: ("Microphone (Logi USB Headset)", WASAPI, 1),
        21: ("Input (btha2dp.sys, MOMENTUM 3)", WDMKS, 2),
    }
    apis = {
        MME:    {"name": "MME", "defaultInputDevice": 2},
        DSOUND: {"name": "Windows DirectSound", "defaultInputDevice": -1},
        WASAPI: {"name": "Windows WASAPI", "defaultInputDevice": 21},
        WDMKS:  {"name": "Windows WDM-KS", "defaultInputDevice": 21},
    }

    def info(index):
        if index not in devices:
            raise OSError("no such device")
        name, api, channels = devices[index]
        return {"name": name, "hostApi": api, "maxInputChannels": channels,
                "defaultSampleRate": 48000.0}

    recorder.pa.get_host_api_count.return_value = len(apis)
    recorder.pa.get_host_api_info_by_index.side_effect = lambda i: apis[i]
    recorder.pa.get_device_count.return_value = max(devices) + 1
    recorder.pa.get_device_info_by_index.side_effect = info
    recorder.pa.is_format_supported.return_value = False
    # As PortAudio reports it: through MME, and so truncated.
    recorder.pa.get_default_input_device_info.return_value = {
        "name": "Microphone (2- Realtek(R) Audio"}

    assert recorder._input_device_index() == 17, (
        "the truncated default did not match its own WASAPI entry")


# ---------------------------------------------- the capture side's races
def test_the_microphone_is_only_held_hot_where_that_is_safe(primable, monkeypatch):
    """A raw ALSA hw: device is exclusive; three held streams would starve
    the recorder that wants it."""
    import whisper_flow.audio as audio_module

    primable.config.keep_mic_hot = True
    monkeypatch.setattr(audio_module, "HOT_MIC_ANYWHERE", False)
    monkeypatch.setattr(sys, "platform", "linux")
    assert primable._mic_hot() is False
    monkeypatch.setattr(sys, "platform", "win32")
    assert primable._mic_hot() is True


def test_a_rescan_leaves_the_audio_system_alone_during_a_recording(primable):
    """Swapping it terminates every stream the old instance opened, a press
    that landed after the caller's idle check included."""
    import whisper_flow.audio as audio_module

    primable._capturing = True
    original = primable.pa
    assert audio_module.rescan_capture_hardware([primable]) is False
    assert primable.pa is original


def test_priming_leaves_a_recording_to_its_own_stream(primable):
    primable._capturing = True
    primable.prime()
    primable.pa.open.assert_not_called()


def test_the_overlay_callback_does_not_hold_up_the_capture_loop(primable):
    """It can block for as long as an overlay takes to start, with the stream
    running and unread: the ring buffer overflows and audio is lost."""
    import threading
    import time

    release = threading.Event()
    done = threading.Event()

    def slow():
        release.wait(5)
        done.set()

    started = time.monotonic()
    primable._fire_ready(slow)
    assert time.monotonic() - started < 0.5      # returned at once
    release.set()
    assert done.wait(2)


def test_a_failing_overlay_callback_is_contained(primable):
    import time

    def boom():
        raise RuntimeError("overlay gone")

    primable._fire_ready(boom)                  # must not raise
    time.sleep(0.05)


def test_audio_already_captured_is_taken_when_the_key_comes_up(primable):
    """The last syllable can be sitting unread in the device's buffer."""
    primable._capture_rate = 16000
    primable.config.sample_rate = 16000
    stream = Mock()
    stream.get_read_available.side_effect = [480, 480, 0]
    stream.read.return_value = b"\x01\x00" * 480
    frames = []
    primable._drain_pending(stream, 480, frames, None)
    assert len(frames) == 2


def test_draining_with_nothing_pending_adds_nothing(primable):
    stream = Mock()
    stream.get_read_available.return_value = 0
    frames = []
    primable._drain_pending(stream, 480, frames, None)
    assert frames == []


def test_a_stream_that_cannot_say_what_is_pending_is_left_alone(primable):
    frames = []
    primable._drain_pending(Mock(), 480, frames, None)      # a Mock answer
    assert frames == []


def test_one_microphone_on_a_two_input_interface_keeps_its_level(recorder):
    """Averaged with the empty input, the voice lost 6dB and gained hiss."""
    import numpy as np

    rng = np.random.default_rng(3)
    voice = (rng.normal(0, 3000, 480)).astype(np.int16)
    hiss = (rng.normal(0, 20, 480)).astype(np.int16)
    both = np.stack([hiss, voice], axis=1).tobytes()
    out = np.frombuffer(recorder._to_mono(both, 2), dtype=np.int16)
    assert np.array_equal(out, voice)


def test_a_stereo_pair_hearing_the_same_voice_is_still_averaged(recorder):
    import numpy as np

    left = np.full(480, 1000, dtype=np.int16)
    right = np.full(480, 600, dtype=np.int16)
    out = np.frombuffer(recorder._to_mono(
        np.stack([left, right], axis=1).tobytes(), 2), dtype=np.int16)
    assert out[0] == 800


def test_an_8khz_headset_is_upsampled_without_a_seam_every_chunk(recorder):
    """Chunk by chunk, each was stretched over its own samples and the step
    to the next chunk was never interpolated: a jump every 30ms."""
    import numpy as np

    recorder.config.sample_rate = 16000
    recorder._reset_resampler()
    t = np.arange(8000) / 8000
    tone = (8000 * np.sin(2 * np.pi * 300 * t)).astype(np.int16)
    out = np.concatenate([
        np.frombuffer(recorder._resample(tone[i:i + 240].tobytes(), 8000, 480),
                      dtype=np.int16)
        for i in range(0, 7920, 240)]).astype(float)
    ideal = 8000 * np.sin(2 * np.pi * 300 * (np.arange(out.size) - 1) / 16000)
    assert np.abs(out[16:] - ideal[16:]).max() < 120


def test_two_full_names_alike_for_31_characters_are_two_microphones():
    from whisper_flow.audio import _same_device

    a = "Microphone Array (Intel Smart Sound Technology for Digital Microphones)"
    b = "Microphone Array (Intel Smart Sound Technology for USB Microphones)"
    assert not _same_device(a, b)
    assert _same_device(a[:31], a) and _same_device(a, a)


def test_a_chosen_microphone_is_followed_by_its_name_when_renumbered():
    from whisper_flow.audio import pinned_index

    realtek = "Microphone (2- Realtek(R) Audio)"
    before = [(17, realtek, "Windows WASAPI")]
    after = [(17, "Headset Microphone (USB)", "Windows WASAPI"),
             (19, realtek, "Windows WASAPI")]
    assert pinned_index(17, realtek, before) == 17
    assert pinned_index(17, realtek, after) == 19
    assert pinned_index(17, realtek, after[:1]) is None      # unplugged
    assert pinned_index(17, None, after) == 17                # saved before names


def test_the_recorder_records_from_the_chosen_mic_not_its_old_number(
        recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    recorder.config.mic_device_name = "Microphone (2- Realtek(R) Audio)"
    monkeypatch.setattr(recorder, "_capture_devices", lambda: [
        (17, "Headset Microphone (USB)", "Windows WASAPI"),
        (19, "Microphone (2- Realtek(R) Audio)", "Windows WASAPI")])
    assert recorder._remap_configured_device(17) == 19
    monkeypatch.setattr(recorder, "_capture_devices", lambda: [
        (17, "Headset Microphone (USB)", "Windows WASAPI")])
    assert recorder._remap_configured_device(17) is None      # the default
