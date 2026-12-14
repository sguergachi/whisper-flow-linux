"""Cancelling what the computer plays out of the microphone.

"I want to be able to whisper, but sometimes the audio from the headphones
can interfere." The leak is simulated here: playback through a delayed,
coloured path into the microphone, under a whisper about as loud as it.
"""

import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from whisper_flow import echo
from whisper_flow.echo import Canceller, EchoSession, ReferenceRing

RATE = 16000
L = 480


def _music(n, rng):
    t = np.arange(n) / RATE
    x = np.zeros(n)
    for f in (220, 277, 330, 440, 554, 660):
        x += (np.sin(2 * np.pi * f * t + rng.uniform(0, 6))
              * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.2, 2) * t)))
    x += 0.5 * np.convolve(rng.standard_normal(n), np.ones(8) / 8, "same")
    return x / np.abs(x).max() * 8000


def _whisper(n, rng):
    w = np.convolve(rng.standard_normal(n), np.hanning(12), "same")
    on = np.sin(2 * np.pi * 0.7 * np.arange(n) / RATE) > 0.3
    return w / np.std(w) * 120 * on


def _scene(delay_ms, seconds=10, whisper_from=5, leak=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = RATE * seconds
    played = _music(n, rng)
    path = rng.standard_normal(400) * np.exp(-np.arange(400) / 60)
    path *= leak / np.abs(path).sum()
    leaked = np.convolve(np.concatenate(
        [np.zeros(int(RATE * delay_ms / 1000)), played]), path)[:n]
    near = _whisper(n, rng)
    near[:RATE * whisper_from] = 0
    mic = leaked + near + rng.standard_normal(n) * 3
    return played, leaked, near, mic


def _run(canceller, mic, played):
    out = np.zeros(len(mic))
    for i in range(0, len(mic) - L + 1, L):
        out[i:i + L] = canceller.process(mic[i:i + L], played[i:i + L])
    return out


def _db(a, b):
    return 10 * np.log10(np.mean(a ** 2) / np.mean(b ** 2))


@pytest.mark.parametrize("delay_ms", [20, 120, 250])
def test_the_headphone_leak_is_cancelled_and_the_whisper_kept(delay_ms):
    """Wired, and Bluetooth's quarter-second: >= 12dB off the leak once
    settled, and what is left of the whisper is the whisper."""
    played, _, near, mic = _scene(delay_ms)
    out = _run(Canceller(L), mic, played)
    settled = slice(RATE * 4, RATE * 5)          # leak only
    assert _db(mic[settled], out[settled]) >= 12
    speech = slice(RATE * 6, RATE * 10)
    assert _db(out[speech] - near[speech], near[speech]) <= -10


def _leak(played, delay_ms, seed=0, leak=0.15):
    """Music through one acoustic path, chosen by seed, into the mic."""
    rng = np.random.default_rng(1000 + seed)
    path = rng.standard_normal(400) * np.exp(-np.arange(400) / 60)
    path *= leak / np.abs(path).sum()
    return np.convolve(np.concatenate(
        [np.zeros(int(RATE * delay_ms / 1000)), played]), path)[:len(played)]


def _dictation(seconds, delay_ms, music_seed, path_seed=0):
    rng = np.random.default_rng(music_seed)
    played = _music(RATE * seconds, rng)
    mic = (_leak(played, delay_ms, path_seed)
           + rng.standard_normal(len(played)) * 3)
    return played, mic


@pytest.mark.parametrize("delay_ms", [20, 120, 250])
def test_the_next_dictation_cancels_from_its_first_second(delay_ms):
    """A filter started from zero takes about a second to learn the path,
    and that second was the first words of every dictation: 1-9dB taken out.
    Started from the last recording's weights, the same path is cancelled
    at once - new music, same headphones."""
    played, mic = _dictation(6, delay_ms, music_seed=0)
    first = Canceller(L)
    _run(first, mic, played)

    again, mic2 = _dictation(2, delay_ms, music_seed=7)
    warm = Canceller(L)
    assert warm.resume(first.learned())
    one = slice(0, RATE)
    assert _db(mic2[one], _run(warm, mic2, again)[one]) >= 12
    assert _db(mic2[one], _run(Canceller(L), mic2, again)[one]) < 10


def test_a_changed_path_is_relearned_not_made_worse():
    """Headphones off since last time: the kept weights fit nothing, and
    the filter learns the new path rather than adding the old one's echo."""
    played, mic = _dictation(6, 120, music_seed=0)
    first = Canceller(L)
    _run(first, mic, played)
    again, mic2 = _dictation(4, 120, music_seed=3, path_seed=5)
    warm = Canceller(L)
    warm.resume(first.learned())
    out = _run(warm, mic2, again)
    assert _db(mic2, out) > 0                    # never louder overall
    late = slice(RATE * 3, RATE * 4)
    assert _db(mic2[late], out[late]) >= 10


def test_a_session_hands_what_it_learned_to_the_next(monkeypatch):
    """Through EchoSession: close() keeps the weights, the next session of
    the same shape starts from them, and they go stale after WARM_S."""
    session = EchoSession(_FakeSource(), RATE, L)
    assert session.warm is False
    session.filter.learned = lambda: (np.ones_like(session.filter.W),
                                      np.ones_like(session.filter.Wf),
                                      np.ones_like(session.filter.err_scale))
    session.close()
    nxt = EchoSession(_FakeSource(), RATE, L)
    assert nxt.warm is True
    assert nxt.filter.Wf.all()
    # Another frame length is another filter.
    assert EchoSession(_FakeSource(), RATE, 320).warm is False
    monkeypatch.setattr(echo, "WARM_S", -1.0)
    assert EchoSession(_FakeSource(), RATE, L).warm is False


def test_a_filter_that_learned_nothing_leaves_nothing():
    assert Canceller(L).learned() is None


def test_with_nothing_playing_the_microphone_is_untouched():
    rng = np.random.default_rng(1)
    mic = _whisper(RATE * 3, rng)
    out = _run(Canceller(L), mic, np.zeros(len(mic)))
    assert np.array_equal(out, mic)


def test_playback_that_does_not_leak_costs_the_voice_nothing():
    """Closed headphones: the reference plays, the microphone never hears
    it, and the whisper must come through as it was."""
    played, _, near, mic = _scene(120, leak=0.0, whisper_from=1)
    out = _run(Canceller(L), mic, played)
    speech = slice(RATE * 2, RATE * 10)
    assert _db(out[speech] - near[speech], near[speech]) <= -15


def test_a_filter_the_path_changed_under_never_adds_sound():
    """Headphones off mid-sentence: the learnt path is wrong at once. The
    output may not be louder than the microphone; the filter starts over."""
    played, _, _, mic = _scene(120, whisper_from=10)
    c = Canceller(L)
    _run(c, mic[:RATE * 4], played[:RATE * 4])
    silent_mic = np.random.default_rng(2).standard_normal(RATE) * 3
    out = _run(c, silent_mic, played[RATE * 4:RATE * 5])
    for i in range(0, RATE - L + 1, L):
        assert np.sum(out[i:i + L] ** 2) <= 2.0 * np.sum(
            silent_mic[i:i + L] ** 2) + L * 4.0 + 1e-6
    assert c.resets >= 1


# --------------------------------------------------------------- the ring
def test_the_ring_places_by_arrival_and_fills_a_gap_with_silence():
    ring = ReferenceRing(RATE)
    t0 = ring.t0
    ring.write(np.ones(160), t0 + 0.010)         # samples 0..160
    ring.write(np.ones(160) * 2, t0 + 0.020)     # contiguous: 160..320
    assert ring.write_pos == 320
    ring.write(np.ones(160) * 3, t0 + 0.500)     # a gap: nothing played
    assert ring.write_pos == 8000
    got = ring.read(0, 8000)
    assert got[:160].tolist() == [1] * 160 and got[160:320].tolist() == [2] * 160
    assert not got[320:7840].any()
    assert got[7840:].tolist() == [3] * 160
    # Not yet arrived, or before anything did: silence.
    assert not ring.read(8000, 480).any()
    assert not ring.read(-1000, 480).any()


# ------------------------------------------------------------ the session
class _FakeSource:
    def __init__(self):
        self.ring = ReferenceRing(RATE)
        self.closed = False

    def close(self):
        self.closed = True


def test_the_session_holds_one_frame_and_loses_none():
    session = EchoSession(_FakeSource(), RATE, L)
    frames = [np.full(L, i, dtype="<i2").tobytes() for i in range(5)]
    out = []
    t = session.ring.t0
    for i, f in enumerate(frames):
        got = session.feed(f, t + (i + 1) * L / RATE)
        assert len(got) == (0 if i == 0 else 1)
        out += got
    out += session.flush()
    # Nothing playing: passed through, in order, every frame there - half a
    # frame late, the residual suppressor's overlapping window.
    assert len(out) == len(frames)
    assert b"".join(out) == (bytes(L) + b"".join(frames))[:L * 2 * 5]
    assert session.flush() == []


def test_the_session_lines_the_two_clocks_up_and_cancels_in_real_time():
    """Reference packets every 10ms, microphone frames every 30ms, each
    arriving a little late and unevenly, 120ms of output latency."""
    played, _, near, mic = _scene(120, seconds=8, whisper_from=8)
    rng = np.random.default_rng(3)
    source = _FakeSource()
    session = EchoSession(source, RATE, L)
    t0 = source.ring.t0
    out = []
    ref_chunk = RATE // 100
    next_ref = 0
    for k in range(len(mic) // L):
        end_t = t0 + (k + 1) * L / RATE
        # The reference that has arrived by the time this frame is read.
        while (next_ref + ref_chunk) / RATE <= (k + 1) * L / RATE:
            arrival = t0 + (next_ref + ref_chunk) / RATE + rng.uniform(0, 0.003)
            source.ring.write(played[next_ref:next_ref + ref_chunk], arrival)
            next_ref += ref_chunk
        pcm = np.clip(mic[k * L:(k + 1) * L], -32768, 32767).astype("<i2")
        out += session.feed(pcm.tobytes(), end_t + rng.uniform(0.001, 0.008))
    out += session.flush()
    got = np.frombuffer(b"".join(out), dtype="<i2").astype(float)
    settled = slice(RATE * 6, RATE * 8)
    assert len(got) == len(mic) // L * L
    assert _db(mic[settled], got[settled]) >= 10


def test_the_session_says_while_the_computer_is_playing():
    """Auto-stop must not take what is left of the echo for a whisper."""
    source = _FakeSource()
    session = EchoSession(source, RATE, L)
    t0 = source.ring.t0
    silent = np.zeros(L, dtype="<i2").tobytes()
    assert session.playing is False
    source.ring.write(np.full(RATE, 3000.0), t0 + 1.0)      # a second of music
    for k in range(10):
        session.feed(silent, t0 + (k + 1) * L / RATE)
    assert session.playing is True
    # Then it stops, and half a second later so does "playing".
    for k in range(10, 60):
        session.feed(silent, t0 + (k + 1) * L / RATE)
    assert session.playing is False


def test_the_session_says_how_loud_a_frame_was_before_cancelling():
    session = EchoSession(_FakeSource(), RATE, L)
    t = session.ring.t0
    session.feed(np.full(L, 500, dtype="<i2").tobytes(), t + L / RATE)
    assert session.in_rms is None                 # nothing handed back yet
    session.feed(np.full(L, 7, dtype="<i2").tobytes(), t + 2 * L / RATE)
    assert session.in_rms == pytest.approx(500.0)
    session.flush()
    assert session.in_rms == pytest.approx(7.0)


def test_a_broken_filter_passes_the_microphone_through(monkeypatch):
    session = EchoSession(_FakeSource(), RATE, L)
    monkeypatch.setattr(session.filter, "process",
                        Mock(side_effect=ValueError("boom")))
    frames = [np.full(L, 7, dtype="<i2").tobytes()] * 3
    out = []
    for f in frames:
        out += session.feed(f)
    out += session.flush()
    assert out == frames


# ---------------------------------------------------------------- starting
def test_switched_off_or_unconfigured_there_is_no_session():
    assert echo.start(SimpleNamespace(echo_cancellation=False), L) is None
    assert echo.start(Mock(), L) is None


def test_an_output_that_cannot_be_heard_is_no_session(monkeypatch):
    def deaf(rate):
        raise RuntimeError("no parec")
    monkeypatch.setattr(echo, "_reference_source", deaf)
    config = SimpleNamespace(echo_cancellation=True, sample_rate=RATE)
    assert echo.start(config, L) is None


def test_switched_on_it_starts_on_the_output(monkeypatch):
    source = _FakeSource()
    monkeypatch.setattr(echo, "_reference_source", lambda rate: source)
    session = echo.start(SimpleNamespace(echo_cancellation=True,
                                         sample_rate=RATE), L)
    assert isinstance(session, EchoSession) and session.source is source
    session.close()
    assert source.closed


def test_the_recorder_keeps_every_frame_through_a_session():
    from whisper_flow.audio import AudioRecorder
    recorder = AudioRecorder.__new__(AudioRecorder)
    recorder._write_level = lambda level_file, buf, before=None: None
    session = EchoSession(_FakeSource(), RATE, L)
    frames = []
    sent = [np.full(L, i, dtype="<i2").tobytes() for i in range(4)]
    for buf in sent:
        frames += AudioRecorder._cancel_echo(session, buf)
    recorder._end_echo(session, frames, None)
    assert len(frames) == len(sent)
    assert b"".join(frames) == (bytes(L) + b"".join(sent))[:L * 2 * 4]
    assert AudioRecorder._cancel_echo(None, sent[0]) == [sent[0]]


def test_the_resampler_keeps_the_pitch_and_the_rate():
    resample = echo.StreamResampler(48000, RATE)
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 1000 * t)
    out = np.concatenate([resample(tone[i:i + 480])
                          for i in range(0, 48000, 480)])
    assert abs(len(out) - RATE) <= 2
    spectrum = np.abs(np.fft.rfft(out[1000:-1000] * np.hanning(len(out) - 2000)))
    freqs = np.fft.rfftfreq(len(out) - 2000, 1 / RATE)
    assert abs(freqs[np.argmax(spectrum)] - 1000) < 5


@pytest.mark.skipif(sys.platform != "win32", reason="WASAPI is Windows'")
def test_the_loopback_starts_or_says_why_not():
    """A runner may have no output device; then it must fail cleanly - the
    thread ends, nothing is left running, the microphone passes through."""
    source = echo.LoopbackReference(RATE)
    try:
        time.sleep(0.5)
    finally:
        source.close()
    assert not source.thread.is_alive()


def test_talking_over_the_music_does_not_undo_the_cancelling():
    """The voice drags an adapting filter off the echo path; measured, the
    leak removed fell from 35dB to 13dB once someone spoke over it. The
    foreground filter keeps what was learned before the voice came in."""
    played, leaked, near, mic = _scene(120, seconds=12, whisper_from=6,
                                       leak=0.3)
    near_loud = near * 25                      # talking, not whispering
    mic = mic - near + near_loud
    out = _run(Canceller(L), mic, played)
    talk = slice(RATE * 8, RATE * 12)
    residual = out[talk] - near_loud[talk]
    assert _db(leaked[talk], residual) >= 15


class _SlowLoopback:
    opened = 0

    def __init__(self):
        type(self).opened += 1
        time.sleep(0.3)
        self.rate = 48000

    def read(self):
        return None

    def close(self):
        pass


def test_the_loopback_does_not_hold_up_the_microphone(monkeypatch):
    """The constructor waited up to 2s for the output device after the
    microphone had started; nothing read the microphone meanwhile."""
    monkeypatch.setattr(echo, "_WasapiLoopback", _SlowLoopback)
    started = time.monotonic()
    source = echo.LoopbackReference(RATE)
    assert time.monotonic() - started < 0.1
    assert not source.ring.read(0, 10).any()      # silence: pass-through
    source.close()


def test_an_output_device_that_goes_away_is_opened_again(monkeypatch):
    class Unplugged:
        opened = 0

        def __init__(self):
            type(self).opened += 1
            self.rate = RATE
            self.reads = 0

        def read(self):
            self.reads += 1
            if type(self).opened == 1 and self.reads > 2:
                raise OSError("COM method 5 failed: 0x88890004")
            return np.ones(160)

        def close(self):
            pass

    monkeypatch.setattr(echo, "_WasapiLoopback", Unplugged)
    monkeypatch.setattr(echo.LoopbackReference, "REOPEN_WAIT_S", 0.01)
    source = echo.LoopbackReference(RATE)
    deadline = time.monotonic() + 2
    while Unplugged.opened < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    source.close()
    assert Unplugged.opened == 2
    assert not source.thread.is_alive()


def test_no_output_device_ends_the_thread_and_says_why(monkeypatch):
    def none():
        raise OSError("GetDefaultAudioEndpoint failed: 0x80070490")

    monkeypatch.setattr(echo, "_WasapiLoopback", none)
    source = echo.LoopbackReference(RATE)
    source.thread.join(1.0)
    assert not source.thread.is_alive() and not source.opened.is_set()


# ------------------------------------------- headphone bleed of a voice
# "It still just spits out exactly what's bleeding from the headphones into
# the mic." A podcast in the headphones, loud enough to leak, through a
# wired output's delay and through Bluetooth's; nobody speaking, then a
# whisper over it.
def _talker(n, rng, amp=6000):
    """Speech-like: a voiced, gliding pitch, syllables and pauses between
    words - the start-stop signal that held the filter back."""
    t = np.arange(n) / RATE
    syllables = np.clip(np.sin(2 * np.pi * 4 * t + rng.uniform(0, 6)), 0, None) ** 1.5
    words = np.sin(2 * np.pi * 0.35 * t + rng.uniform(0, 6)) > -0.4
    phase = 2 * np.pi * np.cumsum(120 * (1 + 0.1 * np.sin(2 * np.pi * 0.7 * t))) / RATE
    voiced = sum(np.sin(h * phase) / h for h in range(1, 25))
    voiced += 0.3 * np.convolve(rng.standard_normal(n), np.ones(4) / 4, "same")
    x = np.convolve(voiced, np.hanning(9), "same") * syllables * words
    return x / np.abs(x).max() * amp


def _bleed(delay_ms, seconds, whisper_from, seed=0):
    rng = np.random.default_rng(seed)
    n = RATE * seconds
    played = _talker(n, rng)
    path = rng.standard_normal(300) * np.exp(-np.arange(300) / 40)
    path *= 0.6 / np.abs(path).sum()
    leaked = np.convolve(np.concatenate(
        [np.zeros(int(RATE * delay_ms / 1000)), played]), path)[:n]
    near = _whisper(n, rng)
    near[:RATE * whisper_from] = 0
    room = rng.standard_normal(n) * 4
    return played, leaked, near, leaked + near + room, room


def _through_a_session(played, mic, session=None, seed=3):
    """Real time: reference packets every 10ms, microphone frames every
    30ms, each arriving a little late. The output, put back in step (the
    residual suppressor hands it back half a frame late)."""
    rng = np.random.default_rng(seed)
    source = _FakeSource()
    session = session or EchoSession(source, RATE, L)
    session.source = source
    session.ring = source.ring
    t0 = source.ring.t0
    out, sent, chunk = [], 0, RATE // 100
    for k in range(len(mic) // L):
        while (sent + chunk) / RATE <= (k + 1) * L / RATE:
            source.ring.write(played[sent:sent + chunk],
                              t0 + (sent + chunk) / RATE + rng.uniform(0, 0.003))
            sent += chunk
        pcm = np.clip(mic[k * L:(k + 1) * L], -32768, 32767).astype("<i2")
        out += session.feed(pcm.tobytes(),
                            t0 + (k + 1) * L / RATE + rng.uniform(0.001, 0.008))
    out += session.flush()
    got = np.frombuffer(b"".join(out), dtype="<i2").astype(float)[L // 2:]
    return np.concatenate([got, np.zeros(len(mic) - len(got))]), session


@pytest.mark.parametrize("delay_ms", [40, 200, 450, 650])
def test_a_voice_bleeding_from_the_headphones_is_taken_down_to_the_room(
        delay_ms):
    """The filter alone left a podcast 1-12dB down - still words, which
    Boost voice levelled back up and Whisper wrote down. Past 360ms it could
    not reach the echo at all. Found by its delay and suppressed where it is
    still the podcast, nothing is left above the room."""
    played, leaked, near, mic, room = _bleed(delay_ms, 9, whisper_from=9)
    got, session = _through_a_session(played, mic)
    assert session.delays.delay == pytest.approx(delay_ms * RATE / 1000,
                                                 abs=RATE * 0.004)
    settled = slice(RATE * 3, RATE * 9)
    to_room = 10 * np.log10(np.mean(mic[settled] ** 2) / np.mean(room[settled] ** 2))
    assert _db(mic[settled], got[settled]) >= to_room - 2


@pytest.mark.parametrize("delay_ms", [40, 450])
def test_a_whisper_over_the_bleed_is_kept_and_the_bleed_is_not(delay_ms):
    played, leaked, near, mic, room = _bleed(delay_ms, 12, whisper_from=6)
    got, _ = _through_a_session(played, mic)
    speech = slice(RATE * 7, RATE * 12)
    # The whisper loses under 2dB ...
    kept = np.dot(got[speech], near[speech]) / np.dot(near[speech], near[speech])
    assert kept >= 10 ** (-2 / 20)
    # ... and what was 4dB under it is now more than 8dB under it.
    left = got[speech] - near[speech] - room[speech]
    assert _db(near[speech], left) >= 8
    assert _db(near[speech], leaked[speech]) < 5


def test_the_delay_is_remembered_for_the_next_dictation():
    played, _, _, mic, _ = _bleed(450, 6, whisper_from=6)
    _, first = _through_a_session(played, mic)
    first.close()
    nxt = EchoSession(_FakeSource(), RATE, L)
    assert nxt.warm and nxt.delays.delay == first.delays.delay
    assert nxt.bulk == first.bulk > 0


def test_the_delay_is_not_invented_from_unrelated_sound():
    """A microphone that hears something else entirely: no delay."""
    rng = np.random.default_rng(5)
    est = echo.DelayEstimator(RATE)
    for _ in range(3):
        est.push(rng.standard_normal(est.window) * 300)
        est.estimate(_talker(est.window + est.max_lag, rng))
    assert est.delay is None


def test_the_suppressor_changes_nothing_where_nothing_plays():
    rng = np.random.default_rng(6)
    s = echo.ResidualSuppressor(L)
    voice = _whisper(RATE * 2, rng)
    out = np.concatenate([s.process(voice[i:i + L], voice[i:i + L], None)
                          for i in range(0, len(voice) - L + 1, L)])
    assert np.allclose(out[L // 2:], voice[:len(out) - L // 2], atol=1e-6)


def test_the_suppressor_keeps_a_voice_the_playback_has_nothing_to_do_with():
    """Music plays, none of it reaches the microphone (closed headphones),
    and a whisper comes through as it was."""
    rng = np.random.default_rng(7)
    s = echo.ResidualSuppressor(L)
    voice = _whisper(RATE * 3, rng)
    music = _music(RATE * 3, rng)
    out = np.concatenate([
        s.process(voice[i:i + L], voice[i:i + L], None, music[i:i + L])
        for i in range(0, len(voice) - L + 1, L)])
    tail = slice(RATE, len(out))
    ref = voice[:len(out) - L // 2][RATE - L // 2:]
    assert _db(ref, out[tail][:len(ref)]) <= 1.0


def test_a_moved_reference_moves_the_filter_with_it():
    c = Canceller(L)
    c.W[3] = 1.0
    c.Wf[3] = 2.0
    c.shift(2)
    assert c.W[1].real.max() == 1.0 and c.Wf[1].real.max() == 2.0
    assert not c.W[3].any() and not c.W[-2:].any()
    c.shift(-1)
    assert c.W[2].real.max() == 1.0 and not c.W[0].any()
