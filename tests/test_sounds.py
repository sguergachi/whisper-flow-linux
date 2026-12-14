"""The start and stop sounds: what they are made of, and when they play.

"A nice satisfying short sound effect, not too loud ... you want to hear it
over and over again. It's not annoying, it's not aggravating." Each claim in
sounds.py's design is held here as a measurement, so a later retune that
adds a click, a harsh edge or a second of tail fails a test instead of
being heard a hundred times a day.
"""

import sys
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from whisper_flow import sounds
from whisper_flow.sounds import RATE, Sounds, render


def _spectrum(x):
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / RATE)
    return freqs, spec


def _pitch(x):
    padded = np.concatenate([x * np.hanning(len(x)), np.zeros(RATE)])
    freqs, spec = _spectrum(padded)
    return freqs[np.argmax(spec)]


def _a_weighted_db(x):
    freqs = np.fft.rfftfreq(len(x), 1 / RATE)
    f2 = freqs ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt(
        (f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)
    weighted = np.fft.irfft(np.fft.rfft(x) * ra, len(x))
    return 10 * np.log10(np.mean(weighted ** 2))


def _highpassed(x):
    """Without the press's thump, which sits under every note."""
    spec = np.fft.rfft(x)
    spec[np.fft.rfftfreq(len(x), 1 / RATE) < 170] = 0
    return np.fft.irfft(spec, len(x))


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_each_sound_is_short_and_quiet_with_no_click(kind):
    x = render(kind)
    assert len(x) / RATE <= 0.3
    peak = 20 * np.log10(np.max(np.abs(x)))
    assert -10 <= peak <= -6, f"{kind} peaks at {peak:.1f}dBFS"
    # Gone, not cut off: the last 10ms are 40dB under the peak and fade to
    # nothing, so the end is not a click either.
    tail = np.max(np.abs(x[-RATE // 100:]))
    assert 20 * np.log10(tail / np.max(np.abs(x))) < -40
    assert abs(x[-1]) < 1e-4
    # No click: the first sample is silence and the first millisecond rises
    # without a step a speaker would turn into a tick. The press's contact
    # is a 1ms snap under a Hann window - a step at this level would be ten
    # times this.
    assert abs(x[0]) < 1e-3
    assert np.max(np.abs(np.diff(x[: RATE // 1000]))) < 0.05


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_nothing_reaches_the_band_where_a_sound_grates(kind):
    """2-5kHz is where the ear is most sensitive; a UI sound with energy
    there is the one people mute. Under 1% here, and nothing above 6kHz."""
    freqs, spec = _spectrum(render(kind))
    total = spec.sum()
    assert spec[(freqs >= 2000) & (freqs < 5000)].sum() / total < 0.01
    assert spec[freqs >= 6000].sum() / total < 0.001


@pytest.mark.parametrize("kind", ["start", "stop"])
def test_each_sound_is_low_and_warm_not_high_pitched(kind):
    """"Too high pitched. It's not satisfying" - and then "still a little
    too high pitched". Tones are liked most under about 500-750Hz, and
    sharpness - weight up high - is what makes a sound unpleasant. The
    answer sits at 180-320Hz, nearly all of the energy is under 1kHz, and
    the spectrum's centre stays under 400Hz."""
    x = render(kind)
    ms = RATE // 1000
    assert 180 <= _pitch(x[80 * ms:200 * ms]) <= 320
    freqs, spec = _spectrum(x)
    assert spec[freqs >= 1000].sum() / spec.sum() < 0.02
    assert (freqs * spec).sum() / spec.sum() < 400


def test_each_is_a_press_and_then_its_answer():
    """"I'm pressing the button and I'm starting something": the press -
    a thump below the notes - is there at once, and the answer arrives
    after it, so the sound has two beats, not one."""
    ms = RATE // 1000
    for kind in ("start", "stop"):
        x = render(kind)
        freqs, spec = _spectrum(np.concatenate([x[:20 * ms], np.zeros(RATE)]))
        assert freqs[np.argmax(spec)] < 180, f"{kind}: no low press first"
        envelope = np.convolve(np.abs(x), np.ones(4 * ms) / (4 * ms), "same")
        press = envelope[:30 * ms].max()
        answer = envelope[55 * ms:110 * ms].max()
        between = envelope[35 * ms:58 * ms].min()
        assert answer >= 0.6 * press, f"{kind}: the answer is lost"
        assert between <= 0.35 * answer, f"{kind}: one beat, not two"


def test_each_has_an_edge_and_not_just_a_body():
    """"It's just missing a little bit more": a sound with no edge has no
    moment. The first two milliseconds carry a crisp snap - energy at
    1-3kHz well above what the body alone has there - and yet it is a
    snap, not a click: it does not start with a step."""
    for kind in ("start", "stop"):
        x = render(kind)
        head = x[: 2 * RATE // 1000]
        freqs, spec = _spectrum(np.concatenate([head, np.zeros(1024)]))
        band = spec[(freqs >= 1000) & (freqs < 3000)].sum() / spec.sum()
        assert band > 0.05, f"{kind}: no snap ({band:.3f})"


def test_the_sounds_are_the_same_on_every_machine():
    """The thock is noise, and seeded: the file is the sound we measured."""
    assert np.array_equal(render("start"), render("start"))


def test_start_rises_and_stop_falls_and_is_quieter():
    start, stop = render("start"), render("stop")
    ms = RATE // 1000
    # The first strike, rung with the press, against the answer.
    first = slice(5 * ms, 50 * ms)
    answer = slice(80 * ms, 200 * ms)
    assert _pitch(start[answer]) > 1.3 * _pitch(_highpassed(start[first]))
    assert _pitch(stop[answer]) < 0.8 * _pitch(_highpassed(stop[first]))
    # And stop lands where start began: lower than start's answer.
    assert _pitch(stop[answer]) < 0.8 * _pitch(start[answer])
    # Quieter as heard: A-weighted, since a lower note carries more energy
    # for the same loudness.
    assert _a_weighted_db(stop) < _a_weighted_db(start)


def test_the_files_are_drawn_once_and_versioned(tmp_path):
    player = Sounds(tmp_path)
    player.prepare()
    start = tmp_path / f"start-v{sounds.VERSION}.wav"
    assert start.exists() and (tmp_path / f"stop-v{sounds.VERSION}.wav").exists()
    with wave.open(str(start)) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, RATE, 2)
    written = start.stat().st_mtime_ns
    player.prepare()
    assert start.stat().st_mtime_ns == written
    assert not list(tmp_path.glob("*.partial"))


def test_switched_off_it_plays_nothing(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(sounds.threading, "Thread",
                        lambda *a, **k: started.append(k) or Mock())
    Sounds(tmp_path, enabled=lambda: False).play("start")
    assert started == []
    Sounds(tmp_path, enabled=lambda: True).play("start")
    assert len(started) == 1


def test_linux_plays_through_the_desktops_own_player(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    import shutil
    monkeypatch.setattr(shutil, "which",
                        lambda name: "/usr/bin/paplay" if name == "paplay" else None)
    launched = []
    monkeypatch.setattr(sounds.subprocess, "Popen",
                        lambda cmd, **k: launched.append(cmd))
    Sounds(tmp_path)._play("stop")
    assert launched == [["paplay", str(tmp_path / f"stop-v{sounds.VERSION}.wav")]]


def test_no_player_is_no_sound_and_no_error(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: None)
    launched = []
    monkeypatch.setattr(sounds.subprocess, "Popen",
                        lambda cmd, **k: launched.append(cmd))
    Sounds(tmp_path)._play("start")
    assert launched == []


def test_windows_plays_it_asynchronously_and_never_beeps(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    calls = []
    fake = SimpleNamespace(SND_FILENAME=0x20000, SND_ASYNC=0x1,
                           SND_NODEFAULT=0x2,
                           PlaySound=lambda path, flags: calls.append((path, flags)))
    monkeypatch.setitem(sys.modules, "winsound", fake)
    Sounds(tmp_path)._play("start")
    (path, flags), = calls
    assert path.endswith(f"start-v{sounds.VERSION}.wav")
    assert flags & fake.SND_ASYNC and flags & fake.SND_NODEFAULT


def test_the_daemon_sounds_the_start_at_mic_open_and_the_stop_after_it(
        tmp_path):
    """Start when the microphone is live - the honest "speak now" - and
    stop only for a recording that sounded its start."""
    from whisper_flow.daemon import WhisperFlowDaemon

    instance = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    instance.hud = Mock()
    instance.tray_icon = None
    instance.is_recording = True
    instance.current_mode = "transcribe"
    instance.recording_start_time = 0.0
    instance.stop_recording_event = None
    instance.hotkey_manager = Mock()
    instance.transcribe_app = Mock()
    instance._level_file = None
    played = []
    instance._sounds = SimpleNamespace(play=played.append)

    instance._stop_recording_locked()
    assert played == [], "a press that never opened the mic made a sound"

    instance.is_recording = True
    instance.current_mode = "transcribe"
    instance._show_hud_now()
    instance._stop_recording_locked()
    assert played == ["start", "stop"]


def test_the_switch_reads_the_config_as_it_is_now(tmp_path):
    from whisper_flow.daemon import WhisperFlowDaemon

    instance = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    instance.config = SimpleNamespace(config_dir=tmp_path, sounds_enabled=True)
    player = instance._sound_player()
    assert player._enabled() is True
    instance.config.sounds_enabled = False
    assert player._enabled() is False
    # A stand-in config that answers everything truthily makes no sound.
    instance._sounds = None
    instance.config = Mock(config_dir=tmp_path)
    assert instance._sound_player()._enabled() is False


def test_a_tap_that_ends_before_the_mic_opens_makes_no_sound():
    """The key came up during a slow open: the mic opening afterwards must
    not say "speak now" with nothing held, nor cover the processing pill."""
    import threading

    from whisper_flow.daemon import WhisperFlowDaemon

    instance = WhisperFlowDaemon.__new__(WhisperFlowDaemon)
    instance.hud = Mock()
    instance.tray_icon = None
    instance.is_recording = True
    instance.current_mode = "transcribe"
    instance.recording_start_time = 0.0
    instance.stop_recording_event = threading.Event()
    instance.hotkey_manager = Mock()
    instance.transcribe_app = Mock()
    instance._level_file = None
    played = []
    instance._sounds = SimpleNamespace(play=played.append)

    instance._stop_recording_locked()          # the tap: stop came first
    instance._show_hud_now()                   # then the mic opened
    assert played == []
    instance.hud.show.assert_not_called()
