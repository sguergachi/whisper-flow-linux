"""Windows' own echo cancelling: the microphone opened as a call would be.

The COM calls themselves run only on Windows (the last tests here, on the
Windows CI job). What runs everywhere is the deciding: when the recorder
asks Windows to cancel echo, what it does when Windows cannot, and that
the app's own canceller still runs behind Windows' - a microphone whose
cancelling did nothing let a headset's bleed straight through.
"""

import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import whisper_flow.audio as audio_module
from whisper_flow import aec_win
from whisper_flow.audio import AudioRecorder


@pytest.fixture
def recorder(monkeypatch):
    rec = AudioRecorder.__new__(AudioRecorder)
    rec.config = SimpleNamespace(echo_cancellation=True, sample_rate=16000,
                                 frame_ms=30, mic_device_index=None,
                                 smart_voice_amplification=True)
    rec.pa = Mock()
    rec._warm_stream = None
    rec._warm_chunk = None
    rec._warm_timer = None
    rec._warm_device = None
    rec._last_open_device = None
    rec._avoid_device = None
    rec._devices_logged = True
    rec._stream_lock = threading.Lock()
    monkeypatch.setattr(audio_module, "pyaudio", Mock(paInt16=8))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("WHISPER_FLOW_WINDOWS_CALL_MIC", "1")
    monkeypatch.setattr(rec, "log_input_devices", lambda: None)
    monkeypatch.setattr(rec, "_input_device_index", lambda: 7)
    monkeypatch.setattr(rec, "_native_rate", lambda device: 48000)
    monkeypatch.setattr(rec, "_native_channels", lambda device: 2)
    monkeypatch.setattr(rec, "_device_name",
                        lambda device: "Microphone (Logi USB Headset)")
    return rec


class _Comms:
    native_aec = True
    made = []

    def __init__(self, rate, wanted_name=None, same=None, start=True,
                 leave_level=False):
        self.rate, self.wanted_name, self.start = rate, wanted_name, start
        self.leave_level = leave_level
        _Comms.made.append(self)


def test_dictation_opens_the_microphone_as_the_level_test_does(
        recorder, monkeypatch):
    """"When I do the levels test it shows the levels correctly", and in a
    dictation the waveform was flat: the test opened the microphone plainly,
    the dictation as a call, which can be silent. With echo cancelling on it
    is the plain one too, and the app's own canceller does the cancelling."""
    monkeypatch.delenv("WHISPER_FLOW_WINDOWS_CALL_MIC")
    monkeypatch.setattr(aec_win, "CommsCapture",
                        Mock(side_effect=AssertionError("opened as a call")))
    plain = recorder.pa.open.return_value = Mock()
    assert recorder._open_fresh_stream(480) is plain
    assert recorder.pa.open.call_args.kwargs["input_device_index"] == 7
    monkeypatch.setattr(audio_module.echo, "start",
                        lambda config, chunk: "session")
    assert recorder._start_echo(480, plain) == "session"


def test_on_windows_the_microphone_opens_as_a_call(recorder, monkeypatch):
    _Comms.made = []
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    stream = recorder._open_fresh_stream(480)
    assert isinstance(stream, _Comms)
    assert stream.wanted_name == "Microphone (Logi USB Headset)"
    assert stream.rate == 16000 and stream.start is True
    # Boost voice is on: Windows is asked to leave the level to it.
    assert stream.leave_level is True
    # Windows converts to the recorder's rate: nothing left to resample.
    assert recorder._capture_rate == 16000 and recorder._capture_channels == 1
    recorder.pa.open.assert_not_called()
    # And the app's own canceller still runs behind it: Windows saying it
    # cancels is not Windows cancelling.
    started = []
    monkeypatch.setattr(audio_module.echo, "start",
                        lambda config, chunk: started.append(chunk) or "session")
    assert recorder._start_echo(480, stream) == "session"


def test_priming_asks_for_it_unstarted(recorder, monkeypatch):
    _Comms.made = []
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    recorder._open_fresh_stream(480, start=False)
    assert _Comms.made[-1].start is False


def test_the_default_microphone_is_asked_for_as_the_default(recorder, monkeypatch):
    _Comms.made = []
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    monkeypatch.setattr(recorder, "_input_device_index", lambda: None)
    recorder._open_fresh_stream(480)
    assert _Comms.made[-1].wanted_name is None


def test_a_microphone_without_it_falls_back_and_is_not_asked_again(
        recorder, monkeypatch):
    asked = []

    def no_echo(*a, **k):
        asked.append(a)
        raise aec_win.NoNativeEcho("no AEC on this one")

    monkeypatch.setattr(aec_win, "CommsCapture", no_echo)
    portaudio = Mock()
    recorder.pa.open.return_value = portaudio
    assert recorder._open_fresh_stream(480) is portaudio
    assert recorder._open_fresh_stream(480) is portaudio
    assert len(asked) == 1
    # The app's own canceller is what runs for a PortAudio stream.
    started = []
    monkeypatch.setattr(audio_module.echo, "start",
                        lambda config, chunk: started.append(chunk) or "session")
    assert recorder._start_echo(480, portaudio) == "session"


def test_switched_off_windows_is_never_asked(recorder, monkeypatch):
    recorder.config.echo_cancellation = False
    monkeypatch.setattr(aec_win, "CommsCapture",
                        Mock(side_effect=AssertionError("asked")))
    recorder.pa.open.return_value = Mock()
    recorder._open_fresh_stream(480)


def test_off_windows_it_is_never_asked(recorder, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(aec_win, "CommsCapture",
                        Mock(side_effect=AssertionError("asked")))
    recorder.pa.open.return_value = Mock()
    recorder._open_fresh_stream(480)


def test_a_warm_call_stream_is_let_go_once_echo_cancelling_is_off(
        recorder, monkeypatch):
    warm = Mock(native_aec=True)
    recorder._warm_stream, recorder._warm_chunk = warm, 480
    recorder.config.echo_cancellation = False
    fresh = Mock()
    recorder.pa.open.return_value = fresh
    assert recorder._open_input_stream(480) is fresh
    warm.close.assert_called_once()


def test_with_boost_off_windows_keeps_its_own_levelling(recorder, monkeypatch):
    _Comms.made = []
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    recorder.config.smart_voice_amplification = False
    recorder._open_fresh_stream(480)
    assert _Comms.made[-1].leave_level is False


def test_a_warm_call_stream_opened_for_other_boost_settings_is_let_go(
        recorder, monkeypatch):
    warm = Mock(native_aec=True, leave_level=False)
    recorder._warm_stream, recorder._warm_chunk = warm, 480
    _Comms.made = []
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    fresh = recorder._open_input_stream(480)
    assert fresh is _Comms.made[-1] and fresh.leave_level is True
    warm.close.assert_called_once()


# ------------------------------------------------- the call's processing
def test_with_boost_on_windows_does_not_suppress_or_level_a_whisper():
    """"Voice boost stopped working": a call's noise suppression takes a
    whisper for noise, and its gain control levels the voice before the
    boost can. Both are switched off where Windows allows; echo cancelling
    stays."""
    effects = [(aec_win.AEC_EFFECT, False, True),
               (aec_win.NS_EFFECT.lower(), True, True),
               (aec_win.AGC_EFFECT, True, True),
               ("{6F64ADC3-8211-11E2-8C70-2C27D7F001FA}", True, True)]
    aec, switch_off, stuck = aec_win.plan_effects(effects, leave_level=True)
    assert aec == "on"
    assert switch_off == [aec_win.NS_EFFECT, aec_win.AGC_EFFECT]
    assert stuck == []


def test_what_cannot_be_switched_off_is_said_and_what_is_off_is_left():
    effects = [(aec_win.AEC_EFFECT, True, True),
               (aec_win.NS_EFFECT, False, True),
               (aec_win.AGC_EFFECT, True, False)]
    _, switch_off, stuck = aec_win.plan_effects(effects, leave_level=True)
    assert switch_off == [] and stuck == [aec_win.NS_EFFECT]


def test_with_boost_on_the_deep_suppression_and_compression_go_too():
    """Windows 11 24H2's Voice Clarity: machine-learning noise suppression,
    the surest of all to take a whisper for noise."""
    effects = [(aec_win.AEC_EFFECT, False, True),
               (aec_win.DNS_EFFECT, True, True),
               (aec_win.DRC_EFFECT, True, True)]
    _, switch_off, stuck = aec_win.plan_effects(effects, leave_level=True)
    assert switch_off == [aec_win.DNS_EFFECT, aec_win.DRC_EFFECT]
    assert stuck == []


def test_a_suppressor_that_stays_on_hands_over_to_the_apps_canceller():
    """It would take the whisper out before the boost could lift it. Gain
    control left on only levels it, which the boost does again anyway."""
    aec_win.refuse_if_it_strips_whispers([aec_win.AGC_EFFECT,
                                          aec_win.DRC_EFFECT])
    for suppressor in (aec_win.NS_EFFECT, aec_win.DNS_EFFECT):
        with pytest.raises(aec_win.StripsWhispers):
            aec_win.refuse_if_it_strips_whispers([suppressor])
    assert issubclass(aec_win.StripsWhispers, aec_win.NoNativeEcho)


def test_refused_for_the_boost_is_asked_again_once_the_boost_is_off(
        recorder, monkeypatch):
    asked = []

    def strips(*a, leave_level=False, **k):
        asked.append(leave_level)
        if leave_level:
            raise aec_win.StripsWhispers("its noise suppression stays on")
        return _Comms(*a, leave_level=leave_level, **k)

    monkeypatch.setattr(aec_win, "CommsCapture", strips)
    portaudio = Mock()
    recorder.pa.open.return_value = portaudio
    assert recorder._open_fresh_stream(480) is portaudio
    assert recorder._open_fresh_stream(480) is portaudio
    assert asked == [True]                  # not on every press
    recorder.config.smart_voice_amplification = False
    assert isinstance(recorder._open_fresh_stream(480), _Comms)
    assert asked == [True, False]


def test_with_boost_off_the_call_processing_is_left_alone():
    effects = [(aec_win.AEC_EFFECT, True, True),
               (aec_win.NS_EFFECT, True, True), (aec_win.AGC_EFFECT, True, True)]
    assert aec_win.plan_effects(effects, leave_level=False) == ("on", [], [])


def test_echo_cancelling_listed_off_is_switched_on_or_refused():
    """The control interface only says echo cancelling is supported; the
    list says whether it is running. Trusting the interface logged 'Windows
    is cancelling echo' over a microphone where it was switched off."""
    plan = aec_win.plan_effects
    assert plan([(aec_win.AEC_EFFECT, True, False)], True)[0] == "switch on"
    assert plan([(aec_win.AEC_EFFECT, False, False)], True)[0] == "off"
    assert plan([(aec_win.NS_EFFECT, True, True)], False)[0] is None


def test_an_effect_id_reads_back_as_its_guid():
    import uuid
    raw = uuid.UUID(aec_win.NS_EFFECT).bytes_le
    assert aec_win._guid_text(raw) == aec_win.NS_EFFECT


# ----------------------------------------------------------- the endpoint
def _pointed(monkeypatch, output, refuse=()):
    """What _point_at_the_output asked the control for, and what it said."""
    asked = []

    def call(obj, index, argtypes, *args, what=""):
        asked.append(args[0])
        if args[0] in refuse:
            raise OSError("E_INVALIDARG")

    monkeypatch.setattr(aec_win, "_call", call)
    monkeypatch.setattr(aec_win, "default_output", lambda enumerator: output)
    stream = aec_win.CommsCapture.__new__(aec_win.CommsCapture)
    stream._enumerator = None
    return asked, stream._point_at_the_output(object())


def test_the_echo_reference_is_the_output_music_plays_through(monkeypatch):
    """NULL followed the communications default: music on the speakers, a
    headset set for calls, and the canceller listened to the headset."""
    asked, how = _pointed(monkeypatch, ("{0.0.0}.{speakers}", "Speakers"))
    assert asked == ["{0.0.0}.{speakers}"]
    assert "Speakers" in how


def test_an_output_it_will_not_take_falls_back_to_windows_choice(monkeypatch):
    asked, how = _pointed(monkeypatch, ("{0.0.0}.{x}", "X"),
                          refuse={"{0.0.0}.{x}"})
    assert asked == ["{0.0.0}.{x}", None]
    assert "Windows choosing" in how
    asked, _ = _pointed(monkeypatch, None)
    assert asked == [None]


def test_the_chosen_microphone_is_found_by_its_name():
    names = ["Speakers (Realtek)", "", "Microphone (Logi USB Headset)",
             "Microphone (2- Realtek(R) Audio)"]
    same = audio_module._same_device
    assert aec_win.match_endpoint(names, "Microphone (Logi USB Headset)",
                                  same) == 2
    # MME's spelling, cut at 31 characters, of the same microphone.
    assert aec_win.match_endpoint(names, "Microphone (2- Realtek(R) Audio",
                                  same) == 3
    assert aec_win.match_endpoint(names, None, same) is None
    with pytest.raises(aec_win.NoNativeEcho):
        aec_win.match_endpoint(names, "Webcam Mic", same)


# ------------------------------------------------------------- the reading
def _reading_stream(packets):
    stream = aec_win.CommsCapture.__new__(aec_win.CommsCapture)
    stream._buffer = bytearray()
    stream._lock = threading.Lock()
    stream._active = True

    def pull():
        if not packets:
            return 0
        chunk = packets.pop(0)
        stream._buffer += chunk
        return len(chunk)

    stream._pull = pull
    return stream


def test_a_read_is_exactly_what_was_asked_for_and_keeps_the_rest():
    stream = _reading_stream([b"\x01\x00" * 160, b"\x02\x00" * 400])
    first = stream.read(480)
    assert len(first) == 960
    assert first[:320] == b"\x01\x00" * 160
    assert stream.get_read_available() == 80


def test_a_microphone_that_stops_delivering_is_a_read_error(monkeypatch):
    monkeypatch.setattr(aec_win, "READ_TIMEOUT_S", 0.05)
    stream = _reading_stream([])
    started = time.monotonic()
    with pytest.raises(OSError):
        stream.read(480)
    assert time.monotonic() - started < 1.0


# ------------------------------------------------------------- on Windows
@pytest.mark.skipif(sys.platform != "win32", reason="WASAPI is Windows'")
def test_the_endpoints_can_be_listed_and_named():
    """The vtable indices and the PROPVARIANT read, against the real
    enumerator. A CI runner may have no endpoints; then there is nothing
    to name, and that is fine."""
    import ctypes

    aec_win._co_init()
    enumerator = ctypes.c_void_p()
    hr = ctypes.windll.ole32.CoCreateInstance(
        ctypes.byref(aec_win._guid(aec_win.CLSID_ENUMERATOR)), None,
        aec_win.CLSCTX_ALL, ctypes.byref(aec_win._guid(aec_win.IID_ENUMERATOR)),
        ctypes.byref(enumerator))
    assert hr >= 0
    try:
        for flow in (aec_win.E_RENDER, aec_win.E_CAPTURE):
            collection = ctypes.c_void_p()
            aec_win._call(enumerator, 3, [ctypes.c_int, ctypes.c_ulong,
                                          ctypes.POINTER(ctypes.c_void_p)],
                          flow, aec_win.DEVICE_STATE_ACTIVE,
                          ctypes.byref(collection))
            count = ctypes.c_uint()
            aec_win._call(collection, 3, [ctypes.POINTER(ctypes.c_uint)],
                          ctypes.byref(count))
            for i in range(count.value):
                device = ctypes.c_void_p()
                aec_win._call(collection, 4, [ctypes.c_uint,
                                              ctypes.POINTER(ctypes.c_void_p)],
                              i, ctypes.byref(device))
                assert isinstance(aec_win._friendly_name(device), str)
                aec_win._release(device)
            aec_win._release(collection)
    finally:
        aec_win._release(enumerator)


@pytest.mark.skipif(sys.platform != "win32", reason="WASAPI is Windows'")
def test_a_call_stream_opens_or_says_why_not():
    """No microphone, or one without echo cancelling: a clean refusal the
    recorder turns into its own canceller - never a crash."""
    try:
        stream = aec_win.CommsCapture(16000)
    except (aec_win.NoNativeEcho, OSError):
        return
    try:
        stream.read(160)
    finally:
        stream.close()


def test_a_passing_failure_does_not_switch_it_off_for_the_session(
        recorder, monkeypatch):
    """Busy, or not ready after waking: asked again soon, not never."""
    asked = []

    def busy(*a, **k):
        asked.append(a)
        raise OSError("Initialize failed: 0x8889000A")

    monkeypatch.setattr(aec_win, "CommsCapture", busy)
    recorder.pa.open.return_value = Mock()
    now = [1000.0]
    monkeypatch.setattr(audio_module.time, "monotonic", lambda: now[0])
    recorder._open_fresh_stream(480)
    recorder._open_fresh_stream(480)
    assert len(asked) == 1                       # not on every press
    now[0] += audio_module.NATIVE_ECHO_RETRY_S + 1
    monkeypatch.setattr(aec_win, "CommsCapture", _Comms)
    _Comms.made = []
    assert isinstance(recorder._open_fresh_stream(480), _Comms)


def test_the_default_microphone_without_it_is_asked_again_later(
        recorder, monkeypatch):
    """The user can change which microphone is the default."""
    monkeypatch.setattr(recorder, "_input_device_index", lambda: None)
    asked = []

    def no_echo(*a, **k):
        asked.append(a)
        raise aec_win.NoNativeEcho("not this one")

    monkeypatch.setattr(aec_win, "CommsCapture", no_echo)
    recorder.pa.open.return_value = Mock()
    now = [1000.0]
    monkeypatch.setattr(audio_module.time, "monotonic", lambda: now[0])
    recorder._open_fresh_stream(480)
    recorder._open_fresh_stream(480)
    assert len(asked) == 1
    now[0] += audio_module.NATIVE_ECHO_DEFAULT_RETRY_S + 1
    recorder._open_fresh_stream(480)
    assert len(asked) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="WASAPI is Windows'")
def test_the_bus_question_is_answered_or_declined_on_this_machine():
    """The CI runner may have no microphone: then None, never an exception.
    Where it has one, the COM walk to its device node runs for real."""
    answer = aec_win.capture_is_bluetooth(None, lambda a, b: a == b)
    assert answer in (True, False, None)
    # And for a name nothing is called: declined, not raised.
    assert aec_win.capture_is_bluetooth("no such microphone",
                                        lambda a, b: a == b) is None


@pytest.mark.skipif(sys.platform != "win32", reason="WASAPI is Windows'")
def test_the_default_output_is_read_or_declined_on_this_machine():
    """GetDefaultAudioEndpoint(eRender) and IMMDevice::GetId, for real: an
    endpoint ID and a name, or None on a runner without speakers."""
    import ctypes
    aec_win._co_init()
    enumerator = ctypes.c_void_p()
    hr = ctypes.windll.ole32.CoCreateInstance(
        ctypes.byref(aec_win._guid(aec_win.CLSID_ENUMERATOR)), None,
        aec_win.CLSCTX_ALL, ctypes.byref(aec_win._guid(aec_win.IID_ENUMERATOR)),
        ctypes.byref(enumerator))
    assert hr >= 0
    try:
        output = aec_win.default_output(enumerator)
    finally:
        aec_win._release(enumerator)
    if output is not None:
        endpoint, name = output
        assert endpoint.startswith("{0.0.0.")      # render endpoints' prefix
        assert isinstance(name, str)


# --------------------------------------------- the meter beside the call
class _FakeMeter:
    def __init__(self, chunks=(), fail=False):
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self.chunks = list(chunks)
        self.fail = fail
        self.closed = False

    def _pull(self):
        if self.fail:
            raise OSError("device gone")
        if self.chunks:
            self._buffer += self.chunks.pop(0)
        return 0

    def close(self):
        self.closed = True


def _frame(level, n=480):
    import numpy as np
    return np.full(n, level, dtype="<i2").tobytes()


def _comms_with(meter):
    stream = aec_win.CommsCapture.__new__(aec_win.CommsCapture)
    stream.meter = meter
    stream.raw_rms = None
    return stream


def test_the_meter_reads_the_microphone_before_windows_cancels():
    """Windows hands the call stream only what is left after cancelling; the
    plain stream beside it says how loud it was, frame by frame."""
    stream = _comms_with(_FakeMeter([_frame(900), _frame(40)]))
    stream._measure(480)
    assert stream.raw_rms == pytest.approx(900)
    stream._measure(480)
    assert stream.raw_rms == pytest.approx(40)


def test_a_meter_that_fell_behind_catches_up_to_the_newest_frame():
    backlog = b"".join(_frame(10) for _ in range(6)) + _frame(700)
    stream = _comms_with(_FakeMeter([backlog]))
    stream._measure(480)
    assert stream.raw_rms == pytest.approx(700)


def test_a_meter_that_fails_is_dropped_and_the_stream_goes_on():
    meter = _FakeMeter(fail=True)
    stream = _comms_with(meter)
    stream._measure(480)
    assert stream.meter is None and meter.closed and stream.raw_rms is None
    stream._measure(480)                         # and nothing more is asked
