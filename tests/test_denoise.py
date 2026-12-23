"""The noise filter must quieten the room without touching the voice.

Measured as RMS during speech against RMS during the pauses. Band energy
summed over a whole recording is the wrong measure and was briefly believed:
it counts noise correctly removed from the pauses as speech lost, and gain
that varies in time spreads energy over more bins, so the sum of magnitudes
rises while the power falls. Both made a working filter look broken.
"""

from dataclasses import replace

import numpy as np
import pytest

from whisper_flow import denoise

RATE = 16000


@pytest.fixture()
def recording():
    """Three bursts of voiced-sounding audio, over hum, rumble and hiss.

    Opens with 400ms of room tone so the pre-roll floor is the noise, not
    the first speech burst (which is what whole-clip percentiles used to
    confuse with continuous café noise).
    """
    rng = np.random.default_rng(7)
    moment = np.arange(int(RATE * 4.0)) / RATE
    speech = np.zeros_like(moment)
    for start, length in ((0.5, 0.7), (1.6, 0.9), (3.0, 0.6)):
        span = (moment >= start) & (moment < start + length)
        formants = sum(np.sin(2 * np.pi * hz * moment[span])
                       for hz in (140, 420, 900, 1800)) / 4
        speech[span] = formants * np.hanning(span.sum())
    speech *= 4000

    index = np.arange(speech.size)
    noise = (np.sin(2 * np.pi * 50 * index / RATE) * 900      # mains hum
             + np.sin(2 * np.pi * 22 * index / RATE) * 700    # desk rumble
             + rng.normal(0, 120, speech.size))               # hiss
    voiced = np.abs(speech) > speech.std()
    # The clean voice too: it is what the filtered result should resemble.
    return (speech + noise).astype(np.int16), voiced, speech.astype(np.int16)


def _rms(samples, mask):
    values = samples.astype(float)[mask]
    return float(np.sqrt((values ** 2).mean())) if values.size else 0.0


def _music_bed(seconds: float, rate: int = RATE) -> np.ndarray:
    """A continuous bed with no gaps: the level never rests.

    Music holds the room level up, so every 20ms frame sits near the median
    and the clip reads as "voiced" throughout - the profile that makes the
    pipeline trust a clip whose transcript is actually the music.
    """
    rng = np.random.default_rng(11)
    t = np.arange(int(rate * seconds)) / rate
    bed = (np.sin(2 * np.pi * 120 * t) * 0.6
           + np.sin(2 * np.pi * 340 * t) * 0.4)
    tremolo = 0.75 + 0.25 * np.sin(2 * np.pi * 1.7 * t)   # beat-like AM
    return (bed * tremolo * 2200
            + rng.normal(0, 180, t.size)).astype(np.int16)


def _bursty_speech(seconds: float, rate: int = RATE) -> np.ndarray:
    """Speech-shaped bursts with real gaps: the level histogram is bimodal.

    The opposite of a music bed - there is actual silence between the words,
    which is exactly what a continuous background never provides.
    """
    rng = np.random.default_rng(13)
    out = np.zeros(int(rate * seconds), dtype=np.int16)
    t = np.arange(int(rate * seconds)) / rate
    for start, length in ((0.1, 0.5), (0.9, 0.6), (1.7, 0.5)):
        span = (t >= start) & (t < start + length)
        formants = sum(np.sin(2 * np.pi * hz * t[span])
                       for hz in (140, 420, 900, 1800)) / 4
        out[span] = (formants * np.hanning(span.sum()) * 3000).astype(np.int16)
    out += rng.normal(0, 60, out.size).astype(np.int16)   # quiet room
    return out


def test_a_continuous_bed_is_marked_music_like():
    """Steady level, no silence: the transcript must not be trusted at face
    value, because this is the profile under which Whisper transcribes the
    bed's vocals instead of the speaker."""
    profile = denoise.profile_signal(_music_bed(2.6), RATE)
    assert profile.music_like


def test_speech_with_gaps_is_not_music_like():
    """Real speech leaves silence between words; a music bed does not."""
    profile = denoise.profile_signal(_bursty_speech(2.6), RATE)
    assert not profile.music_like


def test_a_quiet_room_is_not_music_like():
    """Silence has nothing near a median *level* to cluster around."""
    rng = np.random.default_rng(17)
    quiet = rng.normal(0, 40, int(RATE * 2.6)).astype(np.int16)
    assert not denoise.profile_signal(quiet, RATE).music_like


def test_music_like_carries_through_the_empty_profile():
    assert denoise.profile_signal(np.array([], dtype=np.int16), RATE).music_like is False


def test_the_room_gets_quieter_and_the_voice_does_not(recording):
    noisy, voiced, voice_only = recording
    plan = denoise.plan_filters(denoise.profile_signal(noisy, RATE),
                                live=False, pass_index=1)
    # Without the final gain, which would hide what the filters did.
    cleaned = denoise.apply_plan(noisy, RATE, replace(plan, normalize=False))

    quiet_before, quiet_after = _rms(noisy, ~voiced), _rms(cleaned, ~voiced)
    assert quiet_after < quiet_before * 0.7, (
        f"the pauses are still loud: {quiet_before:.0f} -> {quiet_after:.0f}")

    # Against the voice itself, not against the noisy recording. The hum sits
    # on top of the speech as well as between it, so removing it lowers the
    # level during speech too - which is the filter working, not the voice
    # being damaged. What matters is landing near the clean voice.
    spoken = _rms(voice_only, voiced)
    heard = _rms(cleaned, voiced)
    assert 0.85 * spoken < heard < 1.25 * spoken, (
        f"the voice came out at {heard:.0f} against {spoken:.0f} clean")


def test_stricter_gate_multiplier_quiets_pauses_more(recording):
    """Internal gate mult still works (used by unit paths, not a setting)."""
    noisy, voiced, _ = recording
    filtered, _ = denoise.high_pass(noisy, RATE)
    mild = denoise.gate(filtered, RATE, threshold=1.5)
    strict = denoise.gate(filtered, RATE, threshold=4.0)
    quiet_mild = _rms(mild, ~voiced)
    quiet_strict = _rms(strict, ~voiced)
    assert quiet_strict <= quiet_mild * 1.05, (
        f"stricter floor left pauses louder: {quiet_mild:.0f} -> "
        f"{quiet_strict:.0f}")


def test_whisper_mode_ducks_pauses_harder():
    """Whisper path ducks the room more so speech-lift does not raise the bed."""
    assert denoise.gate_floor_db(False) == pytest.approx(denoise.GATE_FLOOR_DB)
    assert denoise.gate_floor_db(True) == pytest.approx(
        denoise.WHISPER_GATE_FLOOR_DB)
    assert denoise.gate_floor_db(True) < denoise.gate_floor_db(False)


def test_the_offset_and_the_rumble_go(recording):
    """A converter's DC offset is not sound, and it eats the boost's headroom."""
    noisy, _, _ = recording
    filtered, _ = denoise.high_pass(noisy, RATE)
    assert abs(float(filtered.mean())) < abs(float(noisy.mean())) + 1
    spectrum = np.abs(np.fft.rfft(filtered.astype(float)))
    frequencies = np.fft.rfftfreq(filtered.size, 1 / RATE)
    raw = np.abs(np.fft.rfft(noisy.astype(float)))
    below = (frequencies > 1) & (frequencies < 60)
    assert spectrum[below].sum() < raw[below].sum() * 0.6, (
        "the high-pass left the hum and rumble behind")


def test_the_filter_runs_in_pieces_without_a_seam():
    """Chunked capture must give the same answer as one pass.

    Without carried state the filter restarts every chunk, and a step at
    each boundary is a click every few milliseconds - louder than what was
    being removed.
    """
    rng = np.random.default_rng(3)
    samples = (rng.normal(0, 3000, RATE)).astype(np.int16)

    whole, _ = denoise.high_pass(samples, RATE)

    pieces, state = [], None
    for start in range(0, samples.size, 480):
        piece, state = denoise.high_pass(samples[start:start + 480],
                                         RATE, state)
        pieces.append(piece)
    joined = np.concatenate(pieces)

    assert joined.size == whole.size
    assert np.allclose(joined, whole, atol=2.0), (
        "chunked filtering does not match a single pass; the state is not "
        "being carried across chunk boundaries")


def test_silence_and_emptiness_survive_it():
    """Nothing here may raise on the edge cases a real recording produces."""
    assert denoise.enhance(np.array([], dtype=np.int16), RATE).size == 0
    silence = np.zeros(RATE, dtype=np.int16)
    assert denoise.enhance(silence, RATE).size == silence.size
    tiny = np.array([5, -5, 5], dtype=np.int16)
    assert denoise.enhance(tiny, RATE).size == tiny.size


def test_the_shortened_kernel_still_is_the_filter():
    """The kernel is truncated for speed; it must not change the answer.

    Written as a convolution, the one-pole's kernel is alpha**k, which is
    spent after a couple of thousand taps. Convolving against a kernel as
    long as the recording costs length-squared - a quarter of a second on a
    few seconds of speech, spent multiplying by zeros - and that lands on
    every transcription. The cut is only safe if it is invisible.
    """
    rng = np.random.default_rng(1)
    samples = (rng.normal(0, 3000, RATE * 2)).astype(np.int16)

    alpha = 1.0 / (2 * np.pi * denoise.HIGHPASS_HZ)
    alpha = alpha / (alpha + 1.0 / RATE)
    exact = np.empty(samples.size)
    carried, previous = 0.0, float(samples[0])
    for i, value in enumerate(samples.astype(float)):
        carried = alpha * (carried + value - previous)
        previous = value
        exact[i] = carried

    got, _ = denoise.high_pass(samples, RATE)
    assert np.abs(got - exact).max() < 0.5, (
        "the truncated kernel no longer matches the one-pole it stands for")


def test_floor_uses_opening_when_room_tone_comes_first():
    """Opening room tone still wins when the user waits before speaking."""
    rng = np.random.default_rng(11)
    n = RATE * 3
    # 300ms of soft hiss, then loud continuous noise mixed with speech.
    audio = rng.normal(0, 80, n).astype(np.float64)
    audio[int(0.3 * RATE):] += rng.normal(0, 2000, n - int(0.3 * RATE))
    samples = np.clip(audio, -32768, 32767).astype(np.int16)

    floor = denoise.measure_floor(samples, RATE)
    opening = denoise.measure_floor(samples, RATE, strategy="opening")
    assert floor <= opening * 1.05
    assert floor < 400, f"expected quiet opening floor, got {floor:.0f}"


def test_floor_recovers_when_speech_starts_at_hud():
    """Speak-at-HUD: first 300ms is voice; later quiet gaps must set the floor."""
    rng = np.random.default_rng(13)
    n = RATE * 3
    audio = rng.normal(0, 60, n)  # quiet room throughout
    # Immediate loud speech for 400ms (HUD appeared, user talks).
    t = np.arange(int(0.4 * RATE)) / RATE
    audio[: t.size] += np.sin(2 * np.pi * 200 * t) * 6000
    # Another burst later, with quiet between.
    t2 = np.arange(int(0.5 * RATE)) / RATE
    start = int(1.5 * RATE)
    audio[start:start + t2.size] += np.sin(2 * np.pi * 220 * t2) * 5000
    samples = np.clip(audio, -32768, 32767).astype(np.int16)

    opening = denoise.measure_floor(samples, RATE, strategy="opening")
    adaptive = denoise.measure_floor(samples, RATE, strategy="adaptive")
    assert adaptive < opening * 0.5, (
        f"adaptive floor {adaptive:.0f} should drop below speech-filled "
        f"opening {opening:.0f}")


def test_cold_open_silence_must_not_zero_the_floor():
    """A freshly opened capture stream starts with ~0.4s of exact digital
    silence. That is device warm-up, not a dead-silent room: the floor must
    come from the room tone in the rest of the clip, or the smart-voice plan
    amplifies a music bed into the transcript.
    """
    rng = np.random.default_rng(17)
    n = RATE * 3
    # 400ms of exact digital silence (cold stream warm-up), then a noisy room.
    audio = np.zeros(n)
    audio[int(0.4 * RATE):] = rng.normal(0, 300, n - int(0.4 * RATE))
    samples = np.clip(audio, -32768, 32767).astype(np.int16)

    opening = denoise.measure_floor(samples, RATE, strategy="opening")
    whole = denoise.measure_floor(samples, RATE, strategy="full")
    adaptive = denoise.measure_floor(samples, RATE)
    assert opening < 0.01, f"opening should be digital silence, got {opening:.2f}"
    assert adaptive == whole, (
        f"adaptive floor {adaptive:.2f} must fall back to the room floor "
        f"{whole:.2f} instead of the warm-up silence")
    # And the ordinary adaptive behaviour is untouched when the opening
    # actually has room tone.
    warm = np.clip(rng.normal(0, 300, n), -32768, 32767).astype(np.int16)
    assert denoise.measure_floor(warm, RATE) > 1.0


def test_low_snr_can_latch_after_minimum_audio():
    noisy, _ = _cafe_whisper(seconds=1.0)
    assert not denoise.is_low_snr(
        noisy[:int(RATE * 0.05)], RATE, min_ms=denoise.SNR_LATCH_MIN_MS)
    assert denoise.is_low_snr(
        noisy, RATE, min_ms=denoise.SNR_LATCH_MIN_MS)


def test_peak_normalise_lifts_a_quiet_recording():
    """Modest AGC: quiet mic gets gain, hard-capped (not 40×)."""
    t = np.arange(RATE) / RATE
    quiet = (np.sin(2 * np.pi * 220 * t) * 200).astype(np.int16)
    out = denoise.normalize_peak(quiet)
    # Cap is NORM_MAX_GAIN (6×) → peak ~1200.
    assert int(np.abs(out).max()) > 1000
    assert int(np.abs(out).max()) <= int(np.abs(quiet).max()) * (
        denoise.NORM_MAX_GAIN + 0.5)
    # Dead signal is left alone (boost territory / nothing to lift).
    dead = (np.sin(2 * np.pi * 220 * t) * 5).astype(np.int16)
    assert int(np.abs(denoise.normalize_peak(dead)).max()) <= 30


def test_peak_normalise_does_not_blow_up_loud_speech():
    t = np.arange(RATE) / RATE
    loud = (np.sin(2 * np.pi * 220 * t) * 20000).astype(np.int16)
    out = denoise.normalize_peak(loud)
    assert int(np.abs(out).max()) <= 32767
    # Already loud enough: left alone (no push toward full scale).
    assert abs(int(np.abs(out).max()) - int(np.abs(loud).max())) < 500


def test_spectral_subtract_cuts_steady_midband_noise():
    """Strong mode: stationary tone under speech should lose energy."""
    rng = np.random.default_rng(3)
    t = np.arange(int(RATE * 2.0)) / RATE
    # Room tone first, then speech + 1kHz fan whine throughout.
    speech = np.zeros_like(t)
    span = (t >= 0.4) & (t < 1.6)
    speech[span] = (np.sin(2 * np.pi * 180 * t[span]) * 0.5
                    + np.sin(2 * np.pi * 900 * t[span]) * 0.5) * 5000
    whine = np.sin(2 * np.pi * 1000 * t) * 1500
    hiss = rng.normal(0, 100, t.size)
    noisy = np.clip(speech + whine + hiss, -32768, 32767).astype(np.int16)

    # noise_ref = opening room tone (whine + hiss, no speech)
    ref = noisy[:int(0.35 * RATE)]
    cleaned = denoise.spectral_subtract(noisy.astype(np.float32), RATE,
                                        noise_ref=ref.astype(np.float32))

    # Measured on the stretch after the speech, where the whine is alone. The
    # whole clip used to be measured, and its figure was flattered by a click
    # at the very start: the overlap-add normalisation blew the first samples
    # up to +-100000, and that garbage moved the band total.
    seg = slice(int(1.7 * RATE), int(1.95 * RATE))
    freqs = np.fft.rfftfreq(seg.stop - seg.start, 1 / RATE)
    before = np.abs(np.fft.rfft(noisy[seg].astype(float)))
    after = np.abs(np.fft.rfft(cleaned[seg].astype(float)))
    band = (freqs > 950) & (freqs < 1050)
    assert after[band].sum() < before[band].sum() * 0.4, (
        "1kHz stationary noise should be reduced by spectral subtraction")


def test_clean_with_spectral_still_preserves_speech(recording):
    noisy, voiced, voice_only = recording
    # Untrimmed pre-roll for the noise profile.
    filtered, _ = denoise.high_pass(noisy, RATE)
    ref = filtered[:int(RATE * denoise.PRE_ROLL_MS / 1000)]
    cleaned = denoise.gate(
        denoise.spectral_subtract(filtered, RATE, noise_ref=ref), RATE)
    spoken = _rms(voice_only, voiced)
    heard = _rms(cleaned, voiced)
    assert heard > 0.5 * spoken, (
        f"strong mode wiped the voice: {heard:.0f} vs {spoken:.0f}")


def test_live_prefixes_share_a_stable_floor():
    """As the capture grows, the pre-roll floor must not drift.

    Live LocalAgreement only works if prepare is deterministic on a shared
    prefix; a floor recomputed from the whole clip would move every pass.
    """
    rng = np.random.default_rng(5)
    full = rng.normal(0, 100, RATE * 4).astype(np.float64)
    full[RATE:] += rng.normal(0, 3000, RATE * 3)  # loud later
    samples = np.clip(full, -32768, 32767).astype(np.int16)

    floor_1s = denoise.measure_floor(samples[:RATE], RATE)
    floor_4s = denoise.measure_floor(samples, RATE)
    assert abs(floor_1s - floor_4s) < 5.0, (
        f"floor drifted as the clip grew: {floor_1s:.1f} -> {floor_4s:.1f}")


def _cafe_whisper(seconds=2.5, speech_peak=180, music_rms=900):
    """Whisper under continuous mid/low music (café-like)."""
    rng = np.random.default_rng(42)
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    # Continuous music bed (bass + mid).
    music = (np.sin(2 * np.pi * 90 * t) * music_rms * 0.6
             + np.sin(2 * np.pi * 220 * t) * music_rms * 0.3
             + rng.normal(0, music_rms * 0.25, n))
    speech = np.zeros(n)
    span = (t >= 0.45) & (t < 2.0)
    # Whisper-ish: weaker, more mid/high formants than bass.
    speech[span] = (
        np.sin(2 * np.pi * 500 * t[span]) * 0.4
        + np.sin(2 * np.pi * 1400 * t[span]) * 0.4
        + np.sin(2 * np.pi * 2400 * t[span]) * 0.2
    ) * speech_peak * np.hanning(span.sum())
    return np.clip(music + speech, -32768, 32767).astype(np.int16), span


def test_cafe_whisper_triggers_low_snr_rescue():
    noisy, _ = _cafe_whisper()
    filtered, _ = denoise.high_pass(noisy, RATE)
    floor = denoise.measure_floor(filtered, RATE)
    assert denoise.is_low_snr(filtered, RATE, floor=floor, gate_threshold=2.2)


def test_quiet_whisper_detected_by_speech_p90_not_peak_spike():
    """Windows log case: peak SNR high, speech p90 tiny — is_whisper True."""
    rng = np.random.default_rng(9)
    n = RATE * 3
    # Quiet room + soft speech bursts + one loud click (fake peak).
    audio = rng.normal(0, 40, n)
    t = np.arange(n) / RATE
    for start in (0.5, 1.4, 2.2):
        span = (t >= start) & (t < start + 0.35)
        audio[span] += np.sin(2 * np.pi * 1800 * t[span]) * 120  # whisper-ish
    audio[int(0.1 * RATE)] = 5000  # spike → high peak SNR
    samples = np.clip(audio, -32768, 32767).astype(np.int16)
    prof = denoise.profile_signal(samples, RATE)
    assert prof.is_whisper, (
        f"expected whisper: p90={prof.speech_p90:.0f} peak_snr={prof.snr_db:.0f} "
        f"speech_snr={prof.speech_snr_db:.0f}")
    plan = denoise.plan_filters(prof, live=False)
    assert plan.speech_norm and plan.gate
    assert plan.speech_norm_max_gain >= denoise.WHISPER_SPEECH_NORM_MAX_GAIN * 0.9


def test_plan_enables_filters_from_signal():
    """Quiet clean speech → light plan; café bed → spectral + soft gate."""
    # Room tone first, then a clear speech burst (speak-after-pause).
    n = RATE * 2
    t = np.arange(n) / RATE
    clean = np.random.default_rng(2).normal(0, 40, n)
    span = (t >= 0.5) & (t < 1.4)
    clean[span] += np.sin(2 * np.pi * 400 * t[span]) * 8000
    clean = np.clip(clean, -32768, 32767).astype(np.int16)
    prof = denoise.profile_signal(clean, RATE)
    plan = denoise.plan_filters(prof, live=False)
    assert not plan.whisper_gate, f"clean speech planned rescue: {plan.reason}"
    assert plan.hpf_hz == denoise.HIGHPASS_HZ or prof.bass_ratio < 0.3

    cafe, _ = _cafe_whisper()
    cprof = denoise.profile_signal(cafe, RATE)
    cplan = denoise.plan_filters(cprof, live=False)
    assert cplan.spectral or cplan.whisper_gate
    assert cplan.hpf_hz >= denoise.SPEECH_BAND_HPF_HZ


def test_live_plan_skips_spectral_unless_rescue():
    t = np.arange(RATE) / RATE
    # Mild room noise, decent speech — spectral on final, not live.
    x = (np.sin(2 * np.pi * 300 * t) * 5000
         + np.random.default_rng(1).normal(0, 250, t.size)).astype(np.int16)
    prof = denoise.profile_signal(x, RATE)
    live = denoise.plan_filters(prof, live=True, force_rescue=False)
    final = denoise.plan_filters(prof, live=False, force_rescue=False)
    if not prof.low_snr:
        assert live.spectral is False
        # Final may still enable spectral if floor warrants it.
        assert final.spectral or final.gate


def test_second_pass_escalates_weak_first_result():
    cafe, _ = _cafe_whisper(speech_peak=100, music_rms=1500)
    # Mild first plan as if we mis-classified.
    mild = denoise.VoicePlan(
        hpf_hz=denoise.HIGHPASS_HZ, spectral=False, gate=True,
        whisper_gate=False, preemph=False, speech_norm=False,
        normalize=True, pass_index=1, reason="test-mild")
    first = denoise.apply_plan(cafe, RATE, mild)
    assert denoise.needs_second_pass(cafe, first, RATE, mild, None)
    plan2 = denoise.escalate_plan(mild, denoise.profile_signal(cafe, RATE))
    assert plan2.pass_index == 2
    assert plan2.whisper_gate and plan2.spectral and plan2.preemph


def test_enhance_final_may_run_two_passes():
    """Café whisper should not leave a near-silent sent clip."""
    cafe, _ = _cafe_whisper(speech_peak=120, music_rms=1400)
    out = denoise.enhance(cafe, RATE, live=False)
    assert int(np.abs(out).max()) > 500


def _band_rms(samples, rate, lo_hz, hi_hz, mask=None):
    """Energy in a frequency band, optionally restricted to a time mask."""
    x = samples.astype(float)
    if mask is not None:
        # Zero outside the mask so the FFT still matches length.
        x = x.copy()
        x[~mask] = 0.0
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(x.size, 1 / rate)
    band = (freqs >= lo_hz) & (freqs <= hi_hz)
    return float(np.sqrt((spec[band] ** 2).mean())) if band.any() else 0.0


def test_cafe_whisper_rescue_lifts_speech_band():
    """Rescue should favour mid-band whisper over café bass vs ordinary path."""
    noisy, span = _cafe_whisper(speech_peak=200, music_rms=1200)
    filtered, _ = denoise.high_pass(noisy, RATE)
    floor = denoise.measure_floor(filtered, RATE)

    ordinary = denoise.enhance(
        noisy, RATE, floor=floor, live=True, force_rescue=False)
    rescued = denoise.enhance(noisy, RATE, floor=floor, force_rescue=True)

    # Whisper formants sit ~500–2500 Hz; bass music is lower.
    def mid_over_bass(x):
        mid = _band_rms(x, RATE, 500, 2500, span)
        bass = _band_rms(x, RATE, 60, 160, span)
        return mid / max(bass, 1.0)

    ratio_ord = mid_over_bass(ordinary)
    ratio_res = mid_over_bass(rescued)
    assert ratio_res > ratio_ord * 1.25, (
        f"rescue did not favour speech band: ordinary ratio {ratio_ord:.2f} "
        f"vs rescue {ratio_res:.2f}")


def test_normalize_speech_lifts_under_music_peak():
    """Global peak norm skips when music is loud; speech norm still lifts some."""
    noisy, span = _cafe_whisper(speech_peak=120, music_rms=4000)
    # Peak is music-dominated so normalize_peak is a no-op.
    after_peak = denoise.normalize_peak(noisy)
    assert int(np.abs(after_peak).max()) >= int(np.abs(noisy).max()) * 0.9

    floor = denoise.measure_floor(noisy.astype(np.float32), RATE)
    after_speech = denoise.normalize_speech(noisy, RATE, floor=floor)
    speech_before = _rms(noisy, span)
    speech_after = _rms(after_speech, span)
    # Capped gain: modest lift, never multi-rail.
    assert speech_after >= speech_before * 0.95
    assert int(np.abs(after_speech).max()) < 32000


# ------------------------------------------- the edges of overlap-add
def test_spectral_subtraction_does_not_blow_up_the_first_samples():
    """The squared windows sum to almost nothing at the very start, and
    dividing by that gain turned an rms of 659 into 44453 in the first eight
    samples: a click that clipped, and set the peak the later normalisation
    reads to decide there is nothing left to lift."""
    rate = 16000
    rng = np.random.default_rng(0)
    n = rate * 2
    t = np.arange(n) / rate
    x = (np.sin(2 * np.pi * 300 * t) * 1500 * (t > 0.3)
         + rng.normal(0, 40, n)).astype(np.int16)
    y = denoise.spectral_subtract(x, rate, noise_ref=x[:int(0.25 * rate)])
    assert np.abs(y[:16]).max() < 400, "the start must not click"
    assert np.abs(y).max() < np.abs(x).max() * 1.2


def test_spectral_subtraction_leaves_the_tail_alone_not_silenced():
    rate = 16000
    rng = np.random.default_rng(1)
    x = rng.normal(0, 300, rate).astype(np.int16)
    y = denoise.spectral_subtract(x, rate, noise_ref=x[:3000])
    assert np.abs(y[-8:]).max() > 0, "the last samples were zeroed"


def test_the_fft_convolution_agrees_with_the_direct_sum():
    rng = np.random.default_rng(5)
    signal = rng.normal(0, 1000, 20000).astype(np.float32)
    kernel = (0.97 ** np.arange(1500)).astype(np.float32)
    direct = np.convolve(signal, kernel)
    fast = denoise._convolve(np.tile(signal, 4), kernel)[:direct.size]
    # The tiled input differs after the first copy; compare the first 20000.
    assert np.allclose(direct[:20000], fast[:20000], rtol=1e-3, atol=1.0)


def test_high_pass_is_fast_on_long_audio():
    import time

    rng = np.random.default_rng(6)
    x = rng.normal(0, 800, 16000 * 90).astype(np.int16)
    started = time.monotonic()
    y, _ = denoise.high_pass(x, 16000)
    assert time.monotonic() - started < 0.8, "90s must not take seconds"
    assert y.size == x.size


def test_the_high_pass_on_a_long_dictation_is_linear_in_its_length():
    """One FFT over five minutes was 2**23 points and half a second, on every
    live pass; in blocks it is the same filter at a fraction of the cost."""
    import time

    from whisper_flow import denoise

    rng = np.random.default_rng(0)
    short = rng.normal(0, 1000, 16000 * 4).astype(np.int16)
    filtered, _ = denoise.high_pass(short, 16000)
    alpha = 1 / (1 + 2 * np.pi * denoise.HIGHPASS_HZ / 16000)
    x = short.astype(np.float64)
    ref = np.zeros_like(x)
    y, px = 0.0, x[0]
    for i in range(x.size):
        y = alpha * (y + x[i] - px)
        px = x[i]
        ref[i] = y
    assert np.abs(ref - filtered).max() < 0.05

    long = rng.normal(0, 1000, 16000 * 300).astype(np.int16)
    started = time.perf_counter()
    denoise.high_pass(long, 16000)
    assert time.perf_counter() - started < 1.0       # CI runners are slow
