"""Tests for the transcription request, and the encoder window it asks for."""

import wave
from unittest.mock import Mock

import pytest

from whisper_flow import transcription as transcription_module
from whisper_flow.transcription import (
    AUDIO_CTX_FULL,
    AUDIO_CTX_MIN,
    TranscriptionService,
    audio_context,
    collapse_repetition,
    is_hallucination,
    wav_duration,
)


def test_hallucination_tags_are_rejected():
    assert is_hallucination("*sad music*")
    assert is_hallucination("[Music]")
    assert is_hallucination("BLANK_AUDIO")
    assert not is_hallucination("How are random errors detected?")


# A 38s live take on 2026-08-14 typed this sentence over and over while the
# key was still held. The closing pass was a single copy; live had already
# committed the extras.
_LOOPED_SENTENCE = (
    "I want to be able to modify the waveform by hand, tune it, look up "
    "examples like Dial Kit online and Falcon Kit or Falcon GX online and "
    "rebuild the lab to be intuitive and simple but tunable so I can"
)


def test_a_repeated_sentence_collapses_to_one_copy():
    assert collapse_repetition(" ".join([_LOOPED_SENTENCE] * 5)) == _LOOPED_SENTENCE


def test_real_dictation_is_not_collapsed():
    """The 20:54 closing transcript, said once, must come through intact."""
    assert collapse_repetition(_LOOPED_SENTENCE) == _LOOPED_SENTENCE


def test_a_short_phrase_said_twice_is_kept():
    """'thank you thank you' is speech. Three copies of it is a loop."""
    twice = "thank you thank you"
    assert collapse_repetition(twice) == twice
    assert collapse_repetition("thank you thank you thank you") == "thank you"


def test_no_no_no_is_left_alone():
    assert collapse_repetition("no no no") == "no no no"
    assert collapse_repetition("bye bye bye bye") == "bye bye"


def test_punctuation_does_not_hide_a_loop():
    looped = "Hello there world. Hello there world. Hello there world."
    assert collapse_repetition(looped) == "Hello there world."


def test_a_loop_after_real_speech_keeps_the_prefix():
    prefix = "Okay so the next thing is"
    sentence = "rebuild the lab to be intuitive and simple"
    text = f"{prefix} {sentence} {sentence} {sentence}"
    assert collapse_repetition(text) == f"{prefix} {sentence}"


def test_a_looped_thank_you_is_still_a_hallucination():
    collapsed = collapse_repetition("Thank you. Thank you. Thank you. Thank you.")
    assert collapsed == "Thank you."
    assert is_hallucination(collapsed)


class FakeConfig:
    local_whisper_url = "http://127.0.0.1:8082"
    fast_encoder = True
    beam_size = 1
    best_of = 2
    no_speech_thold = 0.4
    suppress_nst = False


def _wav(path, seconds, rate=16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\0\0" * int(rate * seconds))
    return str(path)


# ------------------------------------------------------------ encoder window
def test_a_short_dictation_asks_for_the_smallest_useful_window():
    """Most dictation is a few seconds, and pays for 30 unless it says so."""
    assert audio_context(1.0) == AUDIO_CTX_MIN
    assert audio_context(3.0) == AUDIO_CTX_MIN
    assert audio_context(8.0) == AUDIO_CTX_MIN


def test_the_window_never_goes_below_the_floor():
    """Under ~768 the transcript drifts even when the speech still fits."""
    for seconds in (0.4, 1.0, 2.0, 5.0, 13.0):
        assert audio_context(seconds) >= AUDIO_CTX_MIN


def test_a_longer_clip_gets_a_window_that_still_contains_it():
    """The window is what the encoder can hear; speech past it is lost."""
    for seconds in (16.0, 20.0, 24.0):
        context = audio_context(seconds)
        assert context == 0 or context / (AUDIO_CTX_FULL / 30.0) >= seconds


def test_the_window_is_asked_for_in_multiples_of_256():
    """whisper.cpp pads audio_ctx to 256, so anything else is a silent round."""
    for seconds in (1.0, 6.0, 12.0, 15.0, 18.0, 22.0):
        context = audio_context(seconds)
        assert context % 256 == 0


def test_anything_whisper_would_chunk_gets_the_whole_window():
    """The setting applies per 30s chunk, so a short one deafens every chunk."""
    assert audio_context(30.0) == 0
    assert audio_context(45.0) == 0
    assert audio_context(600.0) == 0


def test_an_unmeasurable_clip_asks_for_nothing_unusual():
    assert audio_context(0.0) == 0
    assert audio_context(-1.0) == 0


# ------------------------------------------------------------- wav duration
def test_duration_is_read_from_the_file(tmp_path):
    assert wav_duration(_wav(tmp_path / "a.wav", 2.5)) == pytest.approx(2.5)


def test_an_unreadable_file_reports_no_duration(tmp_path):
    broken = tmp_path / "broken.wav"
    broken.write_text("not a wav")
    assert wav_duration(str(broken)) == 0.0
    assert wav_duration(str(tmp_path / "missing.wav")) == 0.0


# ----------------------------------------------------------------- the post
def _service_posting(monkeypatch, config):
    posted = {}

    def fake_post(url, files=None, data=None, timeout=None):
        posted["url"] = url
        posted["data"] = data
        posted["timeout"] = timeout
        response = Mock()
        response.json.return_value = {"text": "hello"}
        return response

    monkeypatch.setattr(transcription_module.requests, "post", fake_post)
    return TranscriptionService(config), posted


def test_the_window_is_sent_with_the_audio(tmp_path, monkeypatch):
    """The server takes it per request, so no restart sizes it."""
    service, posted = _service_posting(monkeypatch, FakeConfig())
    assert service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0)) == "hello"
    assert posted["data"]["audio_ctx"] == str(AUDIO_CTX_MIN)


def test_a_long_recording_sends_no_window_at_all(tmp_path, monkeypatch):
    service, posted = _service_posting(monkeypatch, FakeConfig())
    service.transcribe_audio(_wav(tmp_path / "a.wav", 40.0))
    assert "audio_ctx" not in posted["data"]


# ------------------------------------------------------- closing-pass time
def test_the_closing_timeout_grows_with_the_recording():
    """A five-minute recording on a slower-than-realtime machine spent
    the whole flat timeout on the audio and failed at the finish line."""
    from whisper_flow.transcription import final_timeout

    assert final_timeout(0.0) == 300.0
    assert final_timeout(10.0) == 300.0      # short dictation unchanged
    assert final_timeout(300.0) == 1260.0    # the configured maximum
    assert final_timeout(10_000.0) == 3600.0  # capped, never unbounded


def test_the_closing_pass_is_given_the_scaled_timeout(
        tmp_path, monkeypatch):
    service, posted = _service_posting(monkeypatch, FakeConfig())
    service.transcribe_audio(_wav(tmp_path / "a.wav", 300.0))
    assert posted["timeout"] == 1260.0


def test_a_live_pass_keeps_its_short_timeout_on_long_audio(
        tmp_path, monkeypatch):
    """Live passes name their timeout so a slow one cannot hold the
    closing pass hostage; scaling must not leak into them."""
    from whisper_flow.transcription import LIVE_TIMEOUT

    service, posted = _service_posting(monkeypatch, FakeConfig())
    service.transcribe_audio(
        _wav(tmp_path / "a.wav", 300.0), max_retries=1, timeout=LIVE_TIMEOUT)
    assert posted["timeout"] == LIVE_TIMEOUT


def test_a_long_unlooped_transcript_survives_collapse_intact():
    """Ordinary long speech has no loop in it; the check itself must not
    eat it (or take seconds over it - it runs on every pass)."""
    import random

    rng = random.Random(7)
    words = [f"word{rng.randrange(5000)}" for _ in range(2000)]
    text = " ".join(words)
    assert collapse_repetition(text) == text
    looped = text + " " + " ".join(["said once more"] * 3)
    assert collapse_repetition(looped) == text + " said once more"


def test_turning_the_setting_off_sends_no_audio_ctx(
        tmp_path, monkeypatch):
    """fast_encoder off must not shrink the encoder window.

    Inference still carries temperature / no_speech / language knobs that
    help noisy-room decoding; those are not gated on fast_encoder.
    """
    config = FakeConfig()
    config.fast_encoder = False
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert "audio_ctx" not in posted["data"]
    assert posted["data"].get("temperature") == "0.0"
    assert posted["data"].get("language") == "en"


def test_the_shortened_window_is_off_unless_it_is_asked_for():
    """It is worth 1.9x and it changes words. Speed does not get the default.

    Measured against a real whisper.cpp server on base.en, "ask not what your
    country can do for you" came back as "asked not" on two clips of five at
    every window short enough to be worth setting. Someone dictating cannot
    see which words were changed, so this cannot be the behaviour they get
    without choosing it.
    """
    from whisper_flow.config import Config

    # The schema default, not Config() - that reads the user's .env and
    # is True on a machine that turned the setting on.
    assert Config.model_fields["fast_encoder"].default is False


# ------------------------------------------------------------- decode knobs
def test_defaults_are_greedy_and_send_the_usual_thresholds(tmp_path, monkeypatch):
    """A fresh install must not change what is sent to the server."""
    config = FakeConfig()
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert "beam_size" not in posted["data"]
    assert posted["data"].get("no_speech_thold") == "0.4"
    assert "suppress_nst" not in posted["data"]


def test_beam_search_is_sent_with_its_best_of(tmp_path, monkeypatch):
    config = FakeConfig()
    config.beam_size = 5
    config.best_of = 3
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert posted["data"].get("beam_size") == "5"
    assert posted["data"].get("best_of") == "3"


def test_no_speech_threshold_comes_from_settings(tmp_path, monkeypatch):
    config = FakeConfig()
    config.no_speech_thold = 0.6
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert posted["data"].get("no_speech_thold") == "0.6"


def test_suppress_nst_is_sent_only_when_asked_for(tmp_path, monkeypatch):
    config = FakeConfig()
    config.suppress_nst = True
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert posted["data"].get("suppress_nst") == "true"


def test_a_steered_redecode_sends_prompt_and_warmer_temperature(
        tmp_path, monkeypatch):
    """The music re-decode steers whisper: a prompt naming the speech, and
    a non-greedy start so the path that locked onto the music can escape.
    The normal call keeps the deterministic defaults."""
    config = FakeConfig()
    service, posted = _service_posting(monkeypatch, config)
    service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0))
    assert "prompt" not in posted["data"]
    assert posted["data"].get("temperature") == "0.0"

    service.transcribe_audio(
        _wav(tmp_path / "a.wav", 3.0),
        prompt="Transcribe only the speech, ignoring the music.",
        temperature=0.6,
    )
    assert "music" in posted["data"]["prompt"]
    assert posted["data"]["temperature"] == "0.6"
    # The fallback escalation stays as the server expects it.
    assert posted["data"].get("temperature_inc") == "0.2"


def test_a_looped_server_transcript_is_collapsed_before_return(
        tmp_path, monkeypatch):
    """The paste path used to type every copy the decoder invented."""
    config = FakeConfig()
    service, posted = _service_posting(monkeypatch, config)

    def fake_post(url, files=None, data=None, timeout=None):
        posted["url"] = url
        posted["data"] = data
        response = Mock()
        response.json.return_value = {"text": (_LOOPED_SENTENCE + " ") * 4}
        return response

    monkeypatch.setattr(transcription_module.requests, "post", fake_post)
    assert service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0)) == (
        _LOOPED_SENTENCE)


def test_a_looped_filler_is_rejected_as_a_hallucination(
        tmp_path, monkeypatch):
    """Collapse first, then the existing tag check still catches 'Thank you.'"""
    service, _posted = _service_posting(monkeypatch, FakeConfig())

    def fake_post(url, files=None, data=None, timeout=None):
        response = Mock()
        response.json.return_value = {"text": "Thank you. Thank you. Thank you."}
        return response

    monkeypatch.setattr(transcription_module.requests, "post", fake_post)
    assert service.transcribe_audio(_wav(tmp_path / "a.wav", 3.0)) is None


# ------------------------------------------- "Thank you." and counted numbers
def _clip(path, voiced: bool, seconds=2.0, rate=16000):
    import wave

    import numpy as np

    rng = np.random.default_rng(3)
    n = int(rate * seconds)
    tt = np.arange(n) / rate
    sig = rng.normal(0, 60, n)
    if voiced:
        span = (tt > 0.4) & (tt < 1.6)
        sig[span] += np.sin(2 * np.pi * 200 * tt[span]) * 4000
    sig = np.clip(sig, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(sig.tobytes())
    return str(path)


def _service(text):
    from unittest.mock import Mock

    from whisper_flow.transcription import TranscriptionService

    service = TranscriptionService(Mock(local_whisper_url="http://x"))
    service._transcribe_local = lambda *a, **k: text
    return service


def test_thank_you_on_an_empty_clip_is_still_discarded(tmp_path):
    """Whisper's favourite thing to say to silence."""
    assert _service("Thank you.").transcribe_audio(
        _clip(tmp_path / "quiet.wav", voiced=False), max_retries=1) is None


def test_thank_you_with_real_voice_in_the_clip_is_the_dictation(tmp_path):
    """It is also a complete thing to say, and it was being deleted."""
    assert _service("Thank you.").transcribe_audio(
        _clip(tmp_path / "said.wav", voiced=True), max_retries=1) == "Thank you."


def test_other_non_speech_tags_are_discarded_whatever_the_audio(tmp_path):
    """Only the phrases a person might actually say are given the benefit of
    the doubt."""
    assert _service("[MUSIC]").transcribe_audio(
        _clip(tmp_path / "v.wav", voiced=True), max_retries=1) is None
    assert _service("Silence").transcribe_audio(
        _clip(tmp_path / "v2.wav", voiced=True), max_retries=1) is None


def test_a_count_is_not_a_decoder_loop():
    from whisper_flow.transcription import collapse_repetition

    assert collapse_repetition("5 5 5 5 5") == "5 5 5 5 5"
    assert collapse_repetition(
        "one two one two one two one two") == "one two one two one two one two"


def test_a_words_loop_is_still_collapsed():
    from whisper_flow.transcription import collapse_repetition

    assert collapse_repetition(
        "see you later see you later see you later see you later"
    ) == "see you later"
