"""The overlay stays up while the transcript is being worked out.

Letting go of the hotkey used to take the pill down at once, and the words
arrived whenever the transcription finished - a gap with nothing on screen to
say whether anything was happening or whether the dictation had failed. On a
machine transcribing slowly that gap was twenty seconds.

The overlay itself needs GTK 4 and, off Windows, gtk4-layer-shell, so what can
be checked here is the arithmetic behind the animation, the supervisor that
puts the overlay into the state, and the daemon that decides when.
"""

import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from whisper_flow import hud_anim
from whisper_flow import wayland_blur


# ------------------------------------------------------------ the animation
def test_the_sweep_stays_inside_the_bars():
    """A level above 1 draws a bar out through the top of the pill."""
    for tick in range(0, 400):
        levels = hud_anim.sweep(tick * 0.05, 30)
        assert len(levels) == 30
        assert all(0.0 <= level <= 1.0 for level in levels), (
            f"level out of range at t={tick * 0.05}: "
            f"{min(levels)}..{max(levels)}")


def test_the_bump_actually_travels():
    """Otherwise it is a static pattern, which says nothing is happening.

    Sampled inside one pass. Across the wrap the position goes from the last
    bar back to the first, which is the bump continuing rather than stopping,
    and is covered by the repetition and never-empties tests instead.
    """
    period = 1.0 / hud_anim.SWEEP_HZ
    where = []
    for fraction in (0.15, 0.30, 0.45, 0.60, 0.75, 0.90):
        levels = hud_anim.sweep(period * fraction, 30)
        where.append(levels.index(max(levels)))
    assert where == sorted(where), f"the bump went backwards: {where}"
    assert where[0] < where[-1], f"the bump did not move: {where}"
    assert len(set(where)) >= 5, f"the bump barely moved: {where}"


def test_quiet_room_is_low_risk():
    """Clean speech over a soft floor should stay near white."""
    # Quiet floor ~80, speech peaks ~2000 → high SNR.
    history = [80.0] * 40 + [1800.0, 2200.0, 1500.0, 900.0] * 5
    risk = hud_anim.noise_risk(history)
    assert risk < hud_anim.RISK_YELLOW_AT, f"clean room risk too high: {risk}"


def test_cafe_bed_is_high_risk():
    """Loud continuous bed with little dynamic range → red zone."""
    history = [900.0 + (i % 5) * 30 for i in range(60)]
    risk = hud_anim.noise_risk(history)
    assert risk >= hud_anim.RISK_YELLOW_AT, f"café bed not risky enough: {risk}"


def test_low_snr_whisper_is_risky():
    """Whisper barely above room tone maps toward yellow/red."""
    # Floor ~500, peaks ~700 → ~3 dB SNR.
    history = [500.0] * 30 + [650.0, 700.0, 680.0, 620.0] * 8
    risk = hud_anim.noise_risk(history)
    assert risk >= hud_anim.RISK_YELLOW_AT * 0.8, f"low SNR risk low: {risk}"


def test_risk_rgb_moves_white_to_yellow_to_red():
    r0, g0, b0 = hud_anim.risk_rgb(0.0)
    ry, gy, by = hud_anim.risk_rgb(hud_anim.RISK_YELLOW_AT)
    rr, gr, br = hud_anim.risk_rgb(1.0)
    assert g0 > gy >= gr  # green falls white → yellow → red
    assert rr > r0 * 0.9
    assert br < b0


def test_short_history_does_not_flash_red():
    assert hud_anim.noise_risk([]) == 0.0
    assert hud_anim.noise_risk([100.0, 200.0]) == 0.0


def test_a_pause_in_a_quiet_room_is_not_judged():
    """Not talking is not a problem: the pill keeps the last colour.

    Two seconds of silence used to score as the worst SNR there is, and
    the pill went red for the speaker's pause. A wobbling hiss and one key
    click are not a voice either.
    """
    assert hud_anim.noise_risk([20.0] * 80) is None
    assert hud_anim.noise_risk([15.0 + (i % 7) * 3 for i in range(80)]) is None
    assert hud_anim.noise_risk([18.0] * 78 + [400.0, 90.0]) is None


def test_a_voice_arriving_faint_is_red():
    """The wrong microphone: the webcam across the room, not the headset.

    A quiet room keeps the SNR looking fine, so only the voice's own level
    gives it away.
    """
    far = [12.0] * 30 + [25.0, 50.0, 70.0, 48.0, 25.0] * 10
    assert hud_anim.noise_risk(far) >= hud_anim.RISK_RED_AT
    near = [20.0] * 30 + [120.0, 300.0, 450.0, 250.0, 100.0] * 10
    assert hud_anim.noise_risk(near) < hud_anim.RISK_YELLOW_AT
    # The USB headset in issue #26: speech at 150-330, and it is the
    # right microphone.
    headset = [10.0] * 30 + [60.0, 160.0, 330.0, 200.0, 90.0] * 10
    assert hud_anim.noise_risk(headset) < hud_anim.RISK_YELLOW_AT


def test_speaking_the_moment_the_pill_opens_is_not_a_loud_room():
    """A window full of voice has no floor yet; that is not noise."""
    at_once = [300.0, 800.0, 1400.0, 600.0, 250.0] * 4
    assert hud_anim.noise_risk(at_once) < hud_anim.RISK_YELLOW_AT


def test_the_pause_after_a_sentence_does_not_turn_it_red():
    """SNR is the words over the room, not the last half-second over it."""
    history = [25.0] * 10 + [300.0, 800.0, 1400.0, 600.0, 250.0] * 6 + [25.0] * 40
    risk = hud_anim.noise_risk(history)
    assert risk is not None and risk < hud_anim.RISK_YELLOW_AT


def test_a_microphone_handing_back_exact_silence_is_red():
    """Muted or dead: a whole window of zeros, which talking cannot fix."""
    assert hud_anim.noise_risk([0.0] * hud_anim.RMS_HISTORY) == 1.0
    # A cold open's half-second of zeros is not that.
    cold = [0.0] * 15 + [25.0] * 15 + [300.0, 800.0, 1400.0, 600.0, 250.0] * 10
    assert hud_anim.noise_risk(cold) < hud_anim.RISK_YELLOW_AT


def test_speech_drowned_by_the_room_is_red():
    history = [300.0] * 30 + [500.0, 700.0, 900.0, 600.0, 400.0] * 10
    assert hud_anim.noise_risk(history) >= hud_anim.RISK_RED_AT


# ------------------------------------------------------------ Boost voice
# A quiet voice in a quiet room: what the boost is for.
FAINT = [5.0] * 30 + [25.0, 50.0, 70.0, 48.0, 25.0] * 10
NEAR = [20.0] * 30 + [120.0, 300.0, 450.0, 250.0, 100.0] * 10
DROWNED = [300.0] * 30 + [500.0, 700.0, 900.0, 600.0, 400.0] * 10


def test_a_faint_voice_with_boost_on_is_green_not_red():
    """Boost voice levels a quiet voice: that is the boost at work, not a
    transcript at risk, and the pill says so in green."""
    risk, lift = hud_anim.hearing(FAINT, boost=True)
    assert risk < hud_anim.RISK_YELLOW_AT
    assert lift == 1.0
    r, g, b = hud_anim.hearing_rgb(risk, lift)
    assert (r, g, b) == pytest.approx(hud_anim.BOOST_RGB, abs=0.02)
    assert hud_anim.noise_risk(FAINT, boost=True) == risk
    assert hud_anim.boost_lift(FAINT) == lift


def test_a_voice_loud_enough_already_stays_white():
    risk, lift = hud_anim.hearing(NEAR, boost=True)
    assert lift == 0.0
    assert hud_anim.hearing_rgb(risk, lift) == pytest.approx(
        hud_anim.GOOD_RGB, abs=0.05)


def test_without_boost_a_faint_voice_is_still_red_and_never_green():
    risk, lift = hud_anim.hearing(FAINT)
    assert risk >= hud_anim.RISK_RED_AT
    assert lift == 0.0
    assert hud_anim.hearing_rgb(risk, lift) == hud_anim.risk_rgb(risk)


def test_low_confidence_is_still_yellow_or_red_with_boost_on():
    """A drowned voice or a dead microphone is not something the boost
    fixes: red stays for when the words may come back wrong."""
    risk, _ = hud_anim.hearing(DROWNED, boost=True)
    assert risk >= hud_anim.RISK_RED_AT
    assert hud_anim.hearing_rgb(risk, 1.0) == pytest.approx(hud_anim.BAD_RGB)
    assert hud_anim.noise_risk([0.0] * hud_anim.RMS_HISTORY, boost=True) == 1.0
    # Halfway to yellow, a lifted voice is on its way from green to amber.
    r, g, b = hud_anim.hearing_rgb(hud_anim.RISK_YELLOW_AT, 1.0)
    assert (r, g, b) == pytest.approx(hud_anim.WARN_RGB)


def test_a_pause_keeps_the_green_it_had():
    """Silence is not judged, so the lift is not reset to white by it."""
    assert hud_anim.hearing([20.0] * 80, boost=True) == (None, None)


# A real whisper, frame by frame (fail-20261017-211930): 22-39 RMS over a
# room of 15-17, after the key's click. Under VOICE_MIN_RMS throughout.
REAL_WHISPER = [149, 62, 37, 27, 27, 22, 15, 15, 16, 18, 17, 21, 24, 29, 30,
                19, 17, 19, 16, 17, 18, 19, 22, 36, 39, 33, 18, 16, 15, 18,
                16, 15, 18, 18, 25, 26, 17, 16, 15, 15]


def _bars(levels, boost):
    """Each level's bar height, as the overlay's level thread works it out."""
    from whisper_flow.hud_app import (BOOST_PEAK_DECAY, LEVEL_GAMMA,
                                      PEAK_DECAY, PEAK_FLOOR)
    peak, history, out = 0.0, [], []
    decay = BOOST_PEAK_DECAY if boost else PEAK_DECAY
    for value in levels:
        floor = (hud_anim.room_floor(history[-hud_anim.RMS_HISTORY:])
                 if boost else 0.0)
        peak = max(peak * decay, value, 0.0 if boost else PEAK_FLOOR)
        out.append(hud_anim.bar_level(value, peak, floor, boost, LEVEL_GAMMA))
        history.append(value)
    return out


def test_with_the_boost_a_real_whisper_fills_the_bars_and_the_room_does_not():
    """"I want to notice the waveforms getting bigger, to show it's hearing
    me clear." Under the plain scale the whisper's syllables were drawn at
    0.4 of the bar and the room between them at 0.25 - no difference to see.
    With the boost the room sits flat and the syllables stand up."""
    whisper = [i for i, v in enumerate(REAL_WHISPER) if v >= 29 and i > 4]
    room = [i for i, v in enumerate(REAL_WHISPER) if v <= 17 and i > 4]
    boosted, plain = _bars(REAL_WHISPER, True), _bars(REAL_WHISPER, False)
    assert min(boosted[i] for i in whisper) >= 0.5
    assert max(boosted[i] for i in whisper) >= 0.8
    assert max(plain[i] for i in whisper) < 0.5
    assert max(boosted[i] for i in room) <= 0.1


def test_with_the_boost_a_wavering_room_stays_low():
    """A fan's floor of 100 that wavers to 140: never a whisper's height."""
    import random
    rnd = random.Random(4)
    fan = [100 + rnd.uniform(-15, 40) for _ in range(120)]
    assert max(_bars(fan, True)[40:]) < 0.35


def test_with_the_boost_speech_still_reads_as_speech():
    """A normal voice over a quiet room reaches the top, as before."""
    voice = [20] * 30 + [1500, 2200, 1800, 900, 2500, 1200] * 5
    bars = _bars(voice, True)
    assert max(bars[30:]) == 1.0
    assert max(bars[5:30]) <= 0.1


def _colours(levels, boost):
    """The pill's (risk, lift) after each level, as the overlay keeps them:
    a None leaves what the last words earned."""
    risk = lift = 0.0
    out = []
    for i in range(4, len(levels) + 1):
        r, g = hud_anim.hearing(levels[max(0, i - hud_anim.RMS_HISTORY):i],
                                boost)
        risk = risk if r is None else r
        lift = lift if g is None else g
        out.append((risk, lift))
    return out


def test_the_boost_is_seen_lifting_a_real_whisper():
    """It never was: no frame of a whisper reached VOICE_MIN_RMS, so the
    pill never saw a voice to lift, and Boost voice looked like it was off.
    This one is 7-8 dB over its room, which is a real risk once the room has
    been measured - amber then, not green - but it is green until then."""
    colours = _colours(REAL_WHISPER, boost=True)
    assert colours[-1][1] == 1.0
    assert any(lift == 1.0 and risk < hud_anim.RISK_YELLOW_AT
               for risk, lift in colours)


def test_a_clear_whisper_stays_green():
    """Twelve dB and more over a quiet room's hiss: the boost has this."""
    whisper = [10.0, 11.0, 9.0, 10.0] * 8 + [40.0, 55.0, 48.0, 36.0, 12.0] * 10
    risk, lift = _colours(whisper, boost=True)[-1]
    assert lift == 1.0 and risk < hud_anim.RISK_YELLOW_AT
    assert hud_anim.hearing_rgb(risk, lift) == pytest.approx(
        hud_anim.BOOST_RGB, abs=0.02)


def test_without_boost_a_whisper_is_never_green():
    assert all(lift == 0.0 for _, lift in _colours(REAL_WHISPER, boost=False))


def test_a_quiet_room_and_its_key_clicks_are_not_a_whisper():
    room = [10.0, 11.0, 9.0, 10.0, 12.0, 10.0, 9.0, 11.0] * 10
    room[5] = room[40] = 900.0          # the key, down and up
    assert all(lift == 0.0 for _, lift in _colours(room, boost=True))


def test_a_whisper_drowned_by_a_loud_room_is_still_a_warning():
    """The easier SNR is for a quiet room's hiss, not for music or talk."""
    room = [300.0] * 30 + [480.0, 560.0, 620.0, 540.0, 470.0] * 10
    risk, _ = hud_anim.hearing(room, boost=True)
    assert risk >= hud_anim.RISK_RED_AT


def test_the_daemon_marks_a_boosted_recording_and_clears_it(tmp_path):
    from whisper_flow import hud as hud_module
    level = str(tmp_path / "x.levels")
    hud_module.mark_boost(level)
    assert os.path.exists(level + hud_module.BOOST_SUFFIX)
    hud_module.HUD.clear_stop_marker(level)
    assert not os.path.exists(level + hud_module.BOOST_SUFFIX)
    hud_module.mark_boost("")             # no level file: nothing, no error


def test_the_two_sides_agree_on_the_marker():
    source = (Path(__file__).resolve().parents[1] / "src" / "whisper_flow"
              / "hud_app.py").read_text()
    from whisper_flow import hud as hud_module
    assert f'BOOST_SUFFIX = "{hud_module.BOOST_SUFFIX}"' in source


def test_the_sweep_comes_round_again():
    """It runs for as long as the transcription does, so it has to loop.

    Compared by where the bump is rather than by the exact heights: the
    swell underneath has its own, longer period and does not repeat with it.
    """
    period = 1.0 / hud_anim.SWEEP_HZ
    for fraction in (0.0, 0.25, 0.5, 0.75):
        first = hud_anim.sweep(period * fraction, 30)
        later = hud_anim.sweep(period * (fraction + 4), 30)
        assert first.index(max(first)) == later.index(max(later)), (
            f"the sweep did not repeat at {fraction} of a pass")
    # And mid-pass it is unmistakably lit. The bump starts just off the left
    # edge so that it enters rather than appearing, so the ends are dimmer.
    assert max(hud_anim.sweep(period * 0.5, 30)) > 0.7


def test_the_sweep_never_empties_out():
    """A pill of flat bars reads as a hung overlay, not a working one.

    The bump is measured around the ends rather than straight along them, so
    it re-enters at the left as it leaves at the right. Without that there
    is a moment at the end of every pass with nothing lit at all - which is
    the one thing this animation exists not to say. It dims at the crossover,
    with both ends carrying half a bump, and that is as low as it goes.
    """
    peaks = [max(hud_anim.sweep(tick * 0.005, 30)) for tick in range(800)]
    assert min(peaks) > 0.35, (
        f"the sweep faded to {min(peaks):.3f}; the bump does not wrap")
    assert max(peaks) > 0.9


def test_the_spinner_turns_one_way():
    angles = [hud_anim.spinner_angle(t * 0.1) for t in range(10)]
    assert angles == sorted(angles)
    assert angles[0] == 0.0


def test_a_degenerate_bar_count_does_not_explode():
    assert hud_anim.sweep(1.0, 0) == []
    assert len(hud_anim.sweep(1.0, 1)) == 1


# ------------------------------------------------------- the supervisor
@pytest.fixture
def hud(monkeypatch):
    from whisper_flow import hud as hud_module

    overlay = hud_module.HUD()
    monkeypatch.setattr(hud_module, "RESIDENT", True)
    sent = []
    monkeypatch.setattr(overlay, "_command",
                        lambda line: (sent.append(line), True)[1])
    return overlay, sent


def test_processing_tells_a_resident_overlay(hud, tmp_path):
    overlay, sent = hud
    level_file = tmp_path / "levels"
    level_file.write_bytes(b"")
    overlay.processing(str(level_file))
    assert sent == ["processing"]


def test_processing_also_leaves_a_marker_for_an_overlay_with_no_pipe(
        hud, tmp_path):
    """Off Windows the overlay is spawned per recording and has no stdin.

    It polls the level file already, so the marker beside it is the only
    channel that reaches every platform.
    """
    from whisper_flow import hud as hud_module

    overlay, _ = hud
    level_file = tmp_path / "levels"
    level_file.write_bytes(b"")
    overlay.processing(str(level_file))
    assert (tmp_path / ("levels" + hud_module.PROCESSING_SUFFIX)).exists()


def test_the_marker_is_removed_so_the_next_recording_is_clean(hud, tmp_path):
    from whisper_flow import hud as hud_module

    overlay, _ = hud
    level_file = tmp_path / "levels"
    level_file.write_bytes(b"")
    overlay.processing(str(level_file))
    overlay.clear_processing(str(level_file))
    assert not (tmp_path / ("levels" + hud_module.PROCESSING_SUFFIX)).exists()


def test_clearing_a_marker_that_is_not_there_is_not_an_error(hud, tmp_path):
    overlay, _ = hud
    overlay.clear_processing(str(tmp_path / "never-existed"))
    overlay.clear_processing("")


def test_an_overlay_with_no_pipe_is_not_commanded(monkeypatch, tmp_path):
    """_command would start a *resident* overlay where there is none."""
    from whisper_flow import hud as hud_module

    monkeypatch.setattr(hud_module, "RESIDENT", False)
    overlay = hud_module.HUD()
    monkeypatch.setattr(
        overlay, "_command",
        lambda line: pytest.fail("commanded a non-resident overlay"))
    level_file = tmp_path / "levels"
    level_file.write_bytes(b"")
    overlay.processing(str(level_file))
    assert (tmp_path / ("levels" + hud_module.PROCESSING_SUFFIX)).exists()


# ------------------------------------------------------------- the daemon
@pytest.fixture
def daemon(tmp_path, monkeypatch):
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
    level_file = tmp_path / "levels"
    level_file.write_bytes(b"")
    instance._level_file = str(level_file)
    return instance, level_file


def test_letting_go_leaves_the_overlay_up_and_processing(daemon):
    """Hiding it here is the gap this whole change exists to close."""
    instance, level_file = daemon
    instance._stop_recording_locked()

    instance.hud.processing.assert_called_once_with(str(level_file))
    instance.hud.hide.assert_not_called()
    assert level_file.exists(), (
        "the level file is the overlay's own orphan guard - deleting it here "
        "closes the very overlay we just asked to keep waiting")


def test_the_overlay_comes_down_when_the_processing_does(daemon):
    instance, level_file = daemon
    instance._stop_recording_locked()
    instance._take_down_overlay()

    instance.hud.hide.assert_called_once()
    instance.hud.clear_processing.assert_called_once_with(str(level_file))
    assert not level_file.exists()
    assert instance._level_file is None


def test_taking_the_overlay_down_twice_is_harmless(daemon):
    instance, _ = daemon
    instance._take_down_overlay()
    instance._take_down_overlay()


def test_stopping_releases_the_modifiers_we_are_holding(daemon):
    """The stuck Super key: this is where the dictation ends and we let go."""
    instance, _ = daemon
    instance._stop_recording_locked()
    instance.transcribe_app.system_manager.release_stuck_modifiers \
        .assert_called_once()


# ------------------------------------------- the pill before the microphone
def test_the_overlay_is_prepared_at_the_press_not_at_the_microphone(daemon):
    """Opening the first capture stream of a session is slow. The pill is
    asked for as the recording begins, so the first press is acknowledged."""
    instance, level_file = daemon
    instance._hud_point = (30, 40)
    instance._prepare_hud_now("auto_transcribe")

    instance.hud.prepare.assert_called_once_with(
        level_file=str(level_file), point=(30, 40), stop_button=True)


def test_push_to_talk_prepares_without_a_stop_button(daemon):
    instance, _ = daemon
    instance._prepare_hud_now("transcribe")
    assert instance.hud.prepare.call_args.kwargs["stop_button"] is False


def test_a_failed_prepare_never_stops_the_recording(daemon):
    instance, _ = daemon
    instance.hud.prepare.side_effect = RuntimeError("overlay gone")
    instance._prepare_hud_now("transcribe")          # must not raise


def test_the_recording_thread_does_not_prepare_a_second_time(daemon):
    """A second prepare would restart the fade on a pill already on screen."""
    instance, _ = daemon
    instance._prepare_hud_now = lambda mode: pytest.fail("prepared twice")
    instance._get_app_for_mode = lambda mode: (
        _ for _ in ()).throw(RuntimeError("stop here"))
    instance._report_failure = lambda *a, **k: None
    instance._stop_recording = lambda: None
    instance._release_stuck_modifiers = lambda: None
    instance._finish_processing = lambda mode, **_: None
    instance._record_audio_thread("transcribe")


def test_the_press_prepares_before_the_slow_part_of_starting(daemon):
    """The pill is asked for as soon as it has a level file and a place to be:
    ahead of the tray icon swap, the thread start and the backend check."""
    import threading
    from unittest.mock import patch

    instance, _ = daemon
    instance.is_recording = False
    instance.config = Mock()
    instance.backend = Mock()
    instance.backend.working_model.return_value = None
    instance._ptl = None
    instance.tray_icon = Mock()
    order = []
    instance._prepare_hud_now = lambda mode: order.append("prepare")
    instance._warm_backend_for_recording = lambda: order.append("warm")
    type(instance.tray_icon).icon = property(
        lambda self: None, lambda self, value: order.append("icon"))
    instance.create_recording_icon = lambda: object()
    instance._get_app_for_mode = lambda mode: Mock()
    instance._backend_alive_now = lambda: True

    class FakeThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            order.append("thread")

    with patch.object(threading, "Thread", FakeThread):
        assert instance.start_recording("transcribe") is True
    assert order == ["prepare", "icon", "thread", "warm"], order


def test_the_show_that_follows_the_microphone_is_still_sent(daemon):
    """prepare dims the pill; this is what lights it."""
    instance, level_file = daemon
    instance._hud_point = None
    instance.current_mode = "transcribe"
    instance._show_hud_now()
    instance.hud.show.assert_called_once_with(
        level_file=str(level_file), point=None, stop_button=False)


def test_every_recorder_is_primed_at_startup(daemon):
    instance, _ = daemon
    instance.auto_transcribe_app = Mock()
    apps = (instance.transcribe_app, instance.auto_transcribe_app)

    import threading
    done = threading.Event()
    apps[-1].audio_recorder.prime.side_effect = lambda: done.set()
    instance.prewarm_microphone()
    assert done.wait(5), "the microphone was never primed"
    for app in apps:
        app.audio_recorder.prime.assert_called_once()


def test_one_recorder_failing_to_prime_does_not_skip_the_rest(daemon):
    instance, _ = daemon
    instance.auto_transcribe_app = Mock()
    instance.transcribe_app.audio_recorder.prime.side_effect = OSError("no")

    import threading
    done = threading.Event()
    instance.auto_transcribe_app.audio_recorder.prime.side_effect = done.set
    instance.prewarm_microphone()
    assert done.wait(5)
    instance.auto_transcribe_app.audio_recorder.prime.assert_called_once()


# --------------------------------------- cancel, discard, and a stale thread
def _recording_instance(daemon):
    instance, _ = daemon
    instance.is_recording = True
    instance.current_mode = "transcribe"
    instance.hotkey_manager = Mock()
    instance._stop_recording = Mock()
    instance.transcribe_app = Mock()
    return instance


def test_escape_discards_the_recording_instead_of_transcribing_it(daemon):
    """It used to stop and then type what had been said, which is not
    cancelling."""
    instance = _recording_instance(daemon)
    instance.cancel_recording()
    assert instance.transcribe_app.audio_recorder.cancel_requested is True
    instance._stop_recording.assert_called_once()


def test_a_recorder_that_was_cancelled_returns_nothing(monkeypatch, tmp_path):
    from whisper_flow.audio import AudioRecorder

    rec = AudioRecorder.__new__(AudioRecorder)
    rec.cancel_requested = True
    rec.config = Mock(sample_rate=16000, frame_ms=30, keep_mic_hot=False,
                      max_recording_duration=300)
    rec.pa = Mock()
    rec._check_pyaudio = lambda: True
    rec._reset_snr_latch = lambda: None
    rec._open_input_stream = lambda chunk: Mock()
    rec._keep_stream_warm = lambda *a: None
    rec._drain_pending = lambda *a, **k: None
    rec._read_audio_with_timeout = lambda *a, **k: b"\x01\x00" * 480
    rec._write_level = lambda *a: None
    rec._fire_ready = lambda cb: None
    import threading
    stop = threading.Event()
    stop.set()
    assert rec.record_push_to_talk("k", stop_event=stop) is None
    assert rec._capturing is False          # always let go, whatever happened


def test_a_discarded_recording_is_not_reported_as_a_failure(daemon, monkeypatch):
    """A tap too short to speak in copied diagnostics over the clipboard and
    said the recording failed."""
    instance, _ = daemon
    reports = []
    app = Mock()
    app.run_voice_flow_push_to_talk_live.side_effect = (
        lambda *a, **k: setattr(app, "_discarded", True) or False)
    app.run_voice_flow_push_to_talk_daemon = app.run_voice_flow_push_to_talk_live
    instance._get_app_for_mode = lambda mode: app
    instance._healing_transcribe = lambda a: Mock()
    instance._report_failure = lambda *a, **k: reports.append(a)
    instance._stop_recording = lambda: None
    instance._release_stuck_modifiers = lambda: None
    instance._finish_processing = lambda mode, **_: None
    instance.config = Mock(live_transcription=False)
    instance.backend = Mock()
    instance.backend._process = None
    instance.backend.cli_mode.return_value = False
    instance._ensure_backend_running = lambda **k: False
    instance.hotkey_manager.input_status.return_value = {}
    instance.stop_recording_event = None
    instance._record_audio_thread("transcribe")
    assert reports == []


def test_a_recording_that_really_failed_is_still_reported(daemon):
    instance, _ = daemon
    reports = []
    app = Mock()
    app._discarded = False
    app.run_voice_flow_push_to_talk_daemon.return_value = False
    instance._get_app_for_mode = lambda mode: app
    instance._healing_transcribe = lambda a: Mock()
    instance._report_failure = lambda *a, **k: reports.append(a)
    instance._stop_recording = lambda: None
    instance._release_stuck_modifiers = lambda: None
    instance._finish_processing = lambda mode, **_: None
    instance.config = Mock(live_transcription=False)
    instance.backend = Mock()
    instance.backend._process = None
    instance.backend.cli_mode.return_value = False
    instance._ensure_backend_running = lambda **k: False
    instance.hotkey_manager.input_status.return_value = {}
    instance._record_audio_thread("transcribe")
    assert len(reports) == 1


def test_a_stale_thread_does_not_tear_down_the_next_recording(daemon):
    """The watchdog force-stopped it, a new recording began, and then the old
    thread reached its cleanup and stopped that one - and released its lock
    and its overlay."""
    instance, _ = daemon
    stopped, finished = [], []
    app = Mock()
    app.run_voice_flow_push_to_talk_daemon.return_value = True
    instance._get_app_for_mode = lambda mode: app
    instance._healing_transcribe = lambda a: Mock()
    instance._report_failure = lambda *a, **k: None
    instance._stop_recording = lambda: stopped.append(1)
    instance._release_stuck_modifiers = lambda: None
    instance._finish_processing = lambda mode, **_: finished.append(1)
    instance.config = Mock(live_transcription=False)
    instance.backend = Mock()
    instance.backend.cli_mode.return_value = False
    instance.hotkey_manager.input_status.return_value = {}
    instance._recording_gen = 7             # a newer recording has begun
    instance._record_audio_thread("transcribe", 6)
    assert stopped == [] and finished == []


def test_the_current_recording_still_cleans_up_after_itself(daemon):
    instance, _ = daemon
    stopped, finished = [], []
    app = Mock()
    app.run_voice_flow_push_to_talk_daemon.return_value = True
    instance._get_app_for_mode = lambda mode: app
    instance._healing_transcribe = lambda a: Mock()
    instance._report_failure = lambda *a, **k: None
    instance._stop_recording = lambda: stopped.append(1)
    instance._release_stuck_modifiers = lambda: None
    instance._finish_processing = lambda mode, **_: finished.append(1)
    instance.config = Mock(live_transcription=False)
    instance.backend = Mock()
    instance.backend.cli_mode.return_value = False
    instance.hotkey_manager.input_status.return_value = {}
    instance._recording_gen = 7
    instance._record_audio_thread("transcribe", 7)
    assert stopped == [1] and finished == [1]


# --------------------------------------------------------- the overlay source
def _hud_app_source() -> str:
    return (Path(__file__).resolve().parents[1]
            / "src/whisper_flow/hud_app.py").read_text(encoding="utf-8")


def test_the_overlay_stops_reading_levels_once_it_is_processing():
    """There are none coming, and the file is about to be deleted."""
    body = _hud_app_source().split("def _levels_loop(", 1)[1].split(
        "\n    def ", 1)[0]
    assert "PROCESSING_SUFFIX" in body, (
        "an overlay with no command pipe learns about processing from the "
        "marker file, and this is the only place it looks")
    assert "self.processing" in body


def test_a_new_recording_leaves_the_processing_state():
    """Or the second dictation of a session shows a spinner for its waveform."""
    body = _hud_app_source().split("def _begin_show(", 1)[1].split(
        "\n    def ", 1)[0]
    assert "self.processing = False" in body


def test_the_overlay_understands_the_processing_command():
    source = _hud_app_source()
    body = source.split("def _command_loop(", 1)[1]
    assert '"processing"' in body and "begin_processing" in body


def test_the_marker_suffix_matches_on_both_sides():
    """Two modules that cannot import each other have to agree by hand."""
    from whisper_flow import hud as hud_module

    source = _hud_app_source()
    assert f'PROCESSING_SUFFIX = "{hud_module.PROCESSING_SUFFIX}"' in source


def test_the_stop_suffix_matches_on_both_sides():
    """The overlay drops the stop-request marker; the daemon polls it."""
    from whisper_flow import hud as hud_module

    source = _hud_app_source()
    assert f'STOP_SUFFIX = "{hud_module.STOP_SUFFIX}"' in source
    assert "level_file + STOP_SUFFIX" in source, (
        "the overlay must ask for the stop beside the level file, which is "
        "the only path the daemon can watch")


def test_the_stop_button_extrudes_from_an_intact_pill():
    """The pill stays a pill; auto-transcribe grows a small tab under it.

    Hold-to-talk has no tab at all. Auto-transcribe hangs a compact stop
    button from the pill's bottom centre - tucked in, not a notch carved
    into the capsule and not a floating chip with a gap.
    """
    source = _hud_app_source()
    assert "_notched_pill" not in source
    assert "STOP_NOTCH" not in source
    assert "STOP_GAP" not in source, (
        "any air between the pill and the tab makes it a floating chip")
    assert "STOP_OVERLAP" in source
    assert "_draw_stop_button(cr, a)" in source
    # The outline path is always the capsule; the tab is its own shape.
    assert "_squircle(cr, x, y, w, h)" in source
    # Round-rect tab, not a square blob and not a second full-width bar.
    assert "_bottom_round_rect(cr, x0, y0, bw, bh, STOP_BTN_R)" in source
    assert "STOP_BTN_W = 52" in source
    assert "STOP_BTN_H = 24" in source
    assert "STOP_BTN_R = 8.0" in source


def test_the_blur_region_is_the_pill_plus_a_hanging_tab():
    """The frost follows both pieces of glass: capsule plus a round-rect tab."""
    pill = wayland_blur.pill_rects(200, 40, 2.3, 2)
    tab = wayland_blur.rows_translated(
        wayland_blur.rounded_rect_rows(52, 26, 8.0, 2), 79, 32)
    assert pill
    assert tab
    assert min(y for _, y, _, _ in tab) >= 32
    assert max(y for _, y, _, _ in pill) < 40
    # The tab is a narrow centred round-rect, not a full-width slab.
    assert max(x + w for x, _, w, _ in tab) <= 79 + 52


# ------------------------------------------------------- the stop button
def test_auto_modes_show_the_stop_button(daemon):
    """Only the modes that end on silence need a mouse-visible way out.

    Push-to-talk already has one: the user is holding the key.
    """
    instance, level_file = daemon
    instance.current_mode = "auto_transcribe"
    instance._hud_point = None
    instance._show_hud_now()
    assert instance.hud.show.call_args.kwargs["stop_button"] is True

    instance.hud.reset_mock()
    instance.current_mode = "transcribe"
    instance._show_hud_now()
    assert instance.hud.show.call_args.kwargs["stop_button"] is False


def test_pressing_the_stop_button_ends_the_recording(daemon):
    """The overlay's marker is the daemon's stop signal.

    The overlay is a separate process and cannot call back, so it drops a
    file beside the level file and the daemon polls for it.
    """
    import threading
    import time

    instance, level_file = daemon
    instance.current_mode = "auto_transcribe"
    marker = level_file.with_suffix(level_file.suffix + ".stop")
    stopped = []

    def stop():
        stopped.append(1)
        instance.is_recording = False

    instance._stop_recording = stop
    # The watcher sweeps stale markers as it starts, so the press has to land
    # after that, the way a real one does.
    thread = threading.Thread(
        target=instance._watch_hud_stop_request, args=("auto_transcribe",),
        daemon=True)
    thread.start()
    time.sleep(0.1)
    marker.write_bytes(b"1")
    thread.join(timeout=2)

    assert stopped == [1]
    assert not marker.exists(), "the marker must be consumed, not re-seen"


def test_a_stale_stop_marker_cannot_stop_the_next_recording(daemon):
    """An overlay that died after writing its marker must not end the next
    recording the instant it starts."""
    instance, level_file = daemon
    instance.current_mode = "auto_transcribe"
    marker = level_file.with_suffix(level_file.suffix + ".stop")
    marker.write_bytes(b"1")
    instance.is_recording = False

    instance._watch_hud_stop_request("auto_transcribe")

    assert not marker.exists(), "a leftover marker must be swept at the start"


def test_taking_the_overlay_down_clears_the_stop_marker(daemon):
    instance, level_file = daemon
    instance._stop_recording_locked()
    instance._take_down_overlay()

    instance.hud.clear_stop_marker.assert_called_once_with(str(level_file))


def test_the_animation_is_loaded_as_a_sibling_and_shipped():
    """hud_app cannot import through the package, so hud_anim is a file.

    A frozen build only carries files the spec names, and the failure mode
    is the overlay dying at the first import - in front of the user, with
    the pill never appearing at all.
    """
    assert '_load_sibling("hud_anim")' in _hud_app_source()
    spec = (Path(__file__).resolve().parents[1]
            / "packaging/windows/whisper-flow.spec").read_text(encoding="utf-8")
    assert "hud_anim.py" in spec, "the overlay's animation is not bundled"
    assert os.path.exists(Path(__file__).resolve().parents[1]
                          / "src/whisper_flow/hud_anim.py")


# ------------------------------------------- the overlay must not wedge things
def test_a_failing_overlay_does_not_leave_the_daemon_recording(
        temp_config_dir, monkeypatch):
    """start_recording's rollback runs straight through the overlay.

    RESIDENT is Windows-only, so the Linux job never reached the branch where
    putting the overlay into processing tries to start a process - and the
    rollback path asks it to do that in the middle of whatever just failed.
    An exception there skipped the state reset below it, leaving is_recording
    set with no thread to clear it: the watchdog ignores a recording with no
    thread, so every later press was dropped as busy for the rest of the
    daemon's life. That is the failure this whole state exists downstream of,
    and it is worth more than the overlay.
    """
    import sys
    from unittest.mock import patch

    from whisper_flow import hud as hud_module

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_daemon import _stub_daemon

    monkeypatch.setattr(hud_module, "RESIDENT", True)
    daemon = _stub_daemon(temp_config_dir)

    # Fails the overlay's own temp file as well as the level file, which is
    # exactly what the rollback test does and how this surfaced.
    with patch("whisper_flow.daemon.tempfile.mkstemp",
               side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            daemon.start_recording("transcribe")

    assert daemon.is_recording is False, (
        "the overlay threw during rollback and the daemon is still recording")
    assert daemon.current_mode is None
    assert daemon.recording_thread is None


def test_the_resident_overlay_survives_a_disk_that_will_not_take_its_log(
        monkeypatch):
    """It runs on the recording path; an exception here is not a missing
    overlay but a wedged daemon."""
    from unittest.mock import patch

    from whisper_flow import hud as hud_module

    monkeypatch.setattr(hud_module, "RESIDENT", True)
    overlay = hud_module.HUD()
    with patch("whisper_flow.hud.tempfile.mkstemp",
               side_effect=OSError("disk full")):
        assert overlay._resident_process() is None
        overlay.processing("")           # must not raise


def test_the_pill_grows_on_a_spring_that_never_overshoots():
    """Critically damped: it arrives quickly and never passes full size,
    which would clip the pill against the edge of its own window."""
    x, v = 0.0, 0.0
    peak, t, arrived = 0.0, 0.0, None
    while t < 1.0:
        x, v = hud_anim.spring_step(x, v, 1.0, hud_anim.GROW_OMEGA, 1 / 60)
        t += 1 / 60
        peak = max(peak, x)
        if arrived is None and x >= 0.95:
            arrived = t
    assert peak <= 1.0 + 1e-6, f"overshot to {peak}"
    assert arrived is not None and 0.12 <= arrived <= 0.25, arrived


def test_the_spring_does_not_care_about_the_refresh_rate():
    def run(hz):
        x, v = 0.0, 0.0
        for _ in range(int(0.15 * hz)):
            x, v = hud_anim.spring_step(x, v, 1.0, hud_anim.GROW_OMEGA, 1 / hz)
        return x
    assert abs(run(60) - run(144)) < 0.02
    # A frame that took a quarter of a second still lands, not explodes.
    x, _ = hud_anim.spring_step(0.0, 0.0, 1.0, hud_anim.GROW_OMEGA, 0.25)
    assert 0.9 <= x <= 1.0


def test_an_interrupted_spring_bends_rather_than_restarts():
    """Heading out, then told to come back: it slows, turns and returns,
    without jumping to where a fresh start would put it."""
    x, v = 1.0, 0.0
    for _ in range(4):
        x, v = hud_anim.spring_step(x, v, 0.5, hud_anim.SHRINK_OMEGA, 1 / 60)
    assert v < 0
    before = x
    x, v = hud_anim.spring_step(x, v, 1.0, hud_anim.GROW_OMEGA, 1 / 60)
    assert abs(x - before) < 0.05, "the new target made it jump"


def test_fades_pick_up_from_where_they_are():
    assert hud_anim.fade_in_alpha(0.0, 0.0) == 0.0
    assert hud_anim.fade_in_alpha(0.4, 0.0) == 0.4
    assert hud_anim.fade_in_alpha(0.4, 1.0) == 1.0
    # Ease-out in: most of the change early. Ease-in out: most of it late.
    assert hud_anim.fade_in_alpha(0.0, 0.25) > 0.4
    assert hud_anim.fade_out_alpha(1.0, 0.25) > 0.9
    assert hud_anim.fade_out_alpha(0.6, 1.0) == 0.0
