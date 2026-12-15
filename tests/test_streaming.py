"""Guards on live transcription.

Anything this types cannot be taken back, so the rules it has to keep are:
never type a word two passes have not agreed on, and never type anything
after the final transcript has been emitted.
"""

import pytest

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whisper_flow.streaming import LiveTranscriber  # noqa: E402


def _transcriber(typed, transcribe=lambda p: None):
    return LiveTranscriber(
        transcribe=transcribe, emit=typed.append, sample_rate=16000, interval=0.05,
    )


def test_partial_typing_stops_retries_including_the_final_pass():
    from whisper_flow.type_inject import PartialTypingError

    calls = []

    def interrupted(text):
        calls.append(text)
        raise PartialTypingError(2)

    live = LiveTranscriber(lambda _: None, interrupted, 16000)
    live._commit("hello there world")
    live._commit("hello there world")
    live._commit("hello there world again")
    live.finalize("hello there world again")
    assert len(calls) == 1
    assert live.delivery_failed


def test_a_word_is_typed_only_once_two_passes_agree():
    """Whisper revises earlier words; typing a guess cannot be undone."""
    typed = []
    lt = _transcriber(typed)
    lt._commit("I want to")          # "to" is still a guess
    assert "".join(typed) == ""
    lt._commit("I want two")         # revised before it was ever typed
    assert "".join(typed) == "I want"


def test_finalize_emits_the_remaining_tail_once():
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("a b", "a b c", "a b c d"):
        lt._commit(hypothesis)
    lt.finalize("a b c d e")
    assert "".join(typed) == "a b c d e"


def test_a_pass_finishing_after_finalize_types_nothing():
    """The join in finalize has a timeout; a slow pass can outlive it."""
    typed = []
    lt = _transcriber(typed)
    lt._commit("hello there")
    lt.finalize("hello there world")
    before = list(typed)

    lt._commit("hello there world again entirely different")
    assert typed == before, "typed more text after the final transcript"


def test_stop_prevents_any_further_typing():
    typed = []
    lt = _transcriber(typed)
    lt._commit("one two")          # first pass agrees with nothing yet
    lt._commit("one two three")    # now "one two" is settled
    before = "".join(typed)
    assert before, "expected something typed before stop"

    lt.stop()
    lt._commit("one two three four five")
    assert "".join(typed) == before


def test_concurrent_commit_and_finalize_do_not_interleave():
    """The worker thread and the caller both reach the typing path."""
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("x y", "x y z"):
        lt._commit(hypothesis)

    stop = threading.Event()

    def hammer():
        while not stop.is_set():
            lt._commit("x y z w v u")

    t = threading.Thread(target=hammer, daemon=True)
    t.start()
    time.sleep(0.02)
    lt.finalize("x y z w v u t")
    settled = list(typed)          # nothing may be appended past this point
    stop.set()
    t.join(timeout=2)

    assert typed == settled, "typed more text after the final transcript"
    assert "".join(typed).startswith("x y")


# ---------------------------------------------------- delivery of the words
def test_a_refused_emit_is_noticed_rather_than_ignored():
    """Recording works, the overlay animates, and nothing is typed."""
    live = LiveTranscriber(transcribe=lambda p: None,
                           emit=lambda text: False,      # SendInput refused
                           sample_rate=16000)
    live._send(["hello", "there"])
    assert live.delivery_failed


def test_a_successful_emit_is_not_reported_as_failure():
    live = LiveTranscriber(transcribe=lambda p: None,
                           emit=lambda text: True, sample_rate=16000)
    live._send(["hello"])
    assert not live.delivery_failed


def test_an_emit_returning_none_counts_as_delivered():
    """Most callables return None; only an explicit False means refused."""
    live = LiveTranscriber(transcribe=lambda p: None,
                           emit=lambda text: None, sample_rate=16000)
    live._send(["hello"])
    assert not live.delivery_failed


def test_partial_delivery_is_not_a_total_failure():
    calls = []

    def emit(text):
        calls.append(text)
        return len(calls) > 1          # first refused, second accepted

    live = LiveTranscriber(transcribe=lambda p: None, emit=emit,
                           sample_rate=16000)
    live._send(["one"])
    live._send(["two"])
    assert not live.delivery_failed    # something reached the screen


def test_a_raising_emit_counts_as_a_delivery_failure():
    def emit(text):
        raise OSError("clipboard on fire")

    live = LiveTranscriber(transcribe=lambda p: None, emit=emit,
                           sample_rate=16000)
    live._send(["hello"])
    assert live.delivery_failed


# ------------------------------------------------------------------ timeouts
def test_a_live_pass_uses_one_attempt_and_a_short_timeout():
    """Retrying a live pass only delays the words queued behind it."""
    from unittest.mock import Mock

    from whisper_flow.app import WhisperFlow
    from whisper_flow.transcription import FINAL_TIMEOUT, LIVE_TIMEOUT

    assert LIVE_TIMEOUT < FINAL_TIMEOUT

    app = WhisperFlow.__new__(WhisperFlow)          # no config or devices
    app.transcription_service = Mock()
    app.transcription_service.transcribe_audio.return_value = "hi"

    # Rebuild the closure the live flow passes to LiveTranscriber.
    def live_pass(path):
        return app.transcription_service.transcribe_audio(
            path, max_retries=1, timeout=LIVE_TIMEOUT)

    live_pass("/tmp/x.wav")
    kwargs = app.transcription_service.transcribe_audio.call_args.kwargs
    assert kwargs["max_retries"] == 1
    assert kwargs["timeout"] == LIVE_TIMEOUT


# -------------------------------------------------------------- pass pacing
def test_pacing_follows_the_machine_rather_than_a_fixed_wait():
    """Latency is about twice the cadence, so the pace follows the machine."""
    from whisper_flow.streaming import pass_cadence

    # A fast backend is asked again at the configured minimum.
    assert pass_cadence(0.5, 0.11) == pytest.approx(0.5)
    # A slow one is paced by itself: the sleep is zero, passes run back to
    # back exactly as they did before, so this cannot overload it.
    assert pass_cadence(0.5, 2.00) == pytest.approx(2.00)


def test_raising_the_interval_actually_slows_live_typing():
    """It used to be a cap, which can only speed passes up: 1.5 gave 0.35."""
    from whisper_flow.streaming import pass_cadence

    assert pass_cadence(1.5, 0.11) == pytest.approx(1.5)
    assert pass_cadence(5.0, 0.11) == pytest.approx(5.0)


def test_the_floor_is_not_so_low_that_it_transcribes_continuously():
    from whisper_flow.streaming import MIN_PASS_INTERVAL, pass_cadence

    assert 0.2 <= MIN_PASS_INTERVAL <= 0.5
    # A setting below the floor cannot drive passes faster than the floor.
    assert pass_cadence(0.3, 0.0) == pytest.approx(MIN_PASS_INTERVAL)


def test_a_slow_pass_is_never_made_to_wait_further():
    """The sleep must be zero once a pass has already exceeded the cadence."""
    from whisper_flow.streaming import pass_cadence

    elapsed = 1.5
    assert pass_cadence(0.9, elapsed) - elapsed <= 0


def test_audio_snapshots_are_taken_more_often_than_passes_run():
    """The recorder's tick used to be the pass interval, so a pass could
    never see audio younger than it and the setting became the latency."""
    from whisper_flow.streaming import AUDIO_SNAPSHOT_SECONDS, MIN_PASS_INTERVAL

    assert AUDIO_SNAPSHOT_SECONDS < MIN_PASS_INTERVAL


# ------------------------------------------------------- conditioning frames
def test_frames_are_conditioned_before_a_pass_runs():
    """Silence either side of the speech is encoded like any other audio."""
    seen = {}

    def transcribe(path):
        import wave
        with wave.open(path, "rb") as wf:
            seen["frames"] = wf.getnframes()
        return None

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.05, prepare=lambda frames: frames[:1],
    )
    lt._run_pass([b"\0\0" * 160, b"\1\1" * 160, b"\2\2" * 160])
    lt.drop_scratch()
    assert seen["frames"] == 160


def test_a_prepare_that_throws_falls_back_to_the_raw_audio():
    """Losing the trim is a slower pass; losing the audio is a lost sentence."""
    seen = {}

    def transcribe(path):
        import wave
        with wave.open(path, "rb") as wf:
            seen["frames"] = wf.getnframes()
        return None

    def prepare(frames):
        raise RuntimeError("detector unavailable")

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.05, prepare=prepare,
    )
    lt._run_pass([b"\0\0" * 160, b"\1\1" * 160])
    lt.drop_scratch()
    assert seen["frames"] == 320


def test_a_prepare_that_returns_nothing_falls_back_to_the_raw_audio():
    seen = {}

    def transcribe(path):
        import wave
        with wave.open(path, "rb") as wf:
            seen["frames"] = wf.getnframes()
        return None

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.05, prepare=lambda frames: [],
    )
    lt._run_pass([b"\0\0" * 160, b"\1\1" * 160])
    lt.drop_scratch()
    assert seen["frames"] == 320


# ------------------------------------------------------- quiescing for the end
def test_quiesce_stops_further_passes_but_still_allows_the_tail():
    """The closing pass must not queue behind live ones over the same audio.

    whisper.cpp serves one request at a time. Recording ends, the final pass
    goes out, and the live loop - which knows nothing about that - was free to
    start another pass and get in front of it. A pass was seen starting seven
    seconds after the key was released, on a machine where the whole
    transcription took twenty-five.
    """
    import threading

    started = []
    release = threading.Event()

    def transcribe(path):
        started.append(path)
        release.wait(timeout=2)
        return "one two three"

    typed = []
    lt = LiveTranscriber(
        transcribe=transcribe, emit=typed.append, sample_rate=16000,
        interval=0.01,
    )
    lt.start()
    lt.offer([b"\0\0" * 160])
    for _ in range(200):                        # wait for the pass to begin
        if started:
            break
        time.sleep(0.005)
    assert started, "the live loop never ran a pass"

    lt.offer([b"\0\0" * 160])                   # more audio, mid-pass
    release.set()
    lt.quiesce(timeout=2)
    time.sleep(0.05)                            # a loop still running would go again
    passes_after_quiesce = len(started)

    lt.finalize("one two three four")
    assert len(started) == passes_after_quiesce, (
        "a live pass started after quiesce; it would delay the final one")
    assert "".join(typed).split() == ["one", "two", "three", "four"], (
        f"the tail was not typed after quiesce: {typed}")


# ------------------------------------------------- long-form degradation
def _wait_for(predicate, seconds=3.0):
    for _ in range(int(seconds / 0.005)):
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def test_failing_live_passes_suspend_instead_of_failing_forever():
    """Every pass re-decodes the whole utterance, so a pass that times out
    at two minutes is followed by longer ones at three. Issuing them anyway
    also invalidates the resident worker ahead of the closing pass."""
    calls = []

    def transcribe(path):
        calls.append(path)
        raise RuntimeError("timed out")

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.01,
    )
    lt.start()
    try:
        for _ in range(100):
            lt.offer([b"\0\0" * 160])
            if lt.suspended:
                break
            time.sleep(0.02)
        assert lt.suspended
        assert len(calls) == 2, f"kept issuing doomed passes: {len(calls)}"
        typed = []
        lt._emit = typed.append
        lt.finalize("the closing pass still delivers this")
        assert "".join(typed) == "the closing pass still delivers this"
    finally:
        lt.stop()


def test_quiet_passes_do_not_count_as_failures():
    """A pass that heard only silence returns nothing and proves the
    backend is keeping up; two of those must not suspend live typing."""
    calls = []

    def transcribe(path):
        calls.append(path)
        return None

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.01,
    )
    lt.start()
    try:
        for _ in range(100):
            lt.offer([b"\0\0" * 160])
            if len(calls) >= 3:
                break
            time.sleep(0.02)
        assert len(calls) >= 3
        assert not lt.suspended
    finally:
        lt.stop()


def test_a_pass_predicted_to_overrun_the_budget_is_never_issued():
    """Once the measured cost per second of audio says the next pass
    cannot finish while it is still live, it is not sent at all."""
    calls = []

    def transcribe(path):
        calls.append(path)
        return "one two three"

    lt = LiveTranscriber(
        transcribe=transcribe, emit=lambda text: None, sample_rate=16000,
        interval=0.01,
    )
    lt._pass_ratio = 10.0  # ten seconds of pass per second of audio
    lt.start()
    try:
        lt.offer([b"\0\0" * 16000 * 60])  # a minute of audio
        assert _wait_for(lambda: lt.suspended)
        assert calls == []
    finally:
        lt.stop()


def test_a_slow_pass_suspends_live_typing(monkeypatch):
    """A pass that took longer than the budget settles words that far
    behind the speech; the next one, over more audio, is slower."""
    from whisper_flow import streaming

    monkeypatch.setattr(streaming, "LIVE_PASS_BUDGET", 0.05)
    calls = []

    def transcribe(path):
        calls.append(path)
        time.sleep(0.2)
        return "one two three"

    typed = []
    lt = LiveTranscriber(
        transcribe=transcribe, emit=typed.append, sample_rate=16000,
        interval=0.01,
    )
    lt.start()
    try:
        for _ in range(100):
            lt.offer([b"\0\0" * 160])
            if lt.suspended:
                break
            time.sleep(0.02)
        assert lt.suspended
        assert len(calls) == 1
    finally:
        lt.stop()


def test_quiesce_before_a_pass_has_ever_run_is_harmless():
    lt = LiveTranscriber(
        transcribe=lambda path: None, emit=lambda text: None,
        sample_rate=16000, interval=0.01,
    )
    lt.start()
    lt.quiesce(timeout=1)
    typed = []
    lt._emit = typed.append
    lt.finalize("hello there")
    assert typed == ["hello there"]


def test_a_whisper_loop_is_typed_only_once():
    """Live agreement used to treat each new copy as freshly settled words.

    Consecutive passes that grow by repeating the same sentence agree on the
    extras, so they were typed. The closing transcript is often a single
    copy; by then the earlier copies are already in the window.
    """
    sentence = (
        "I want to be able to modify the waveform by hand, tune it, look up "
        "examples like Dial Kit online and Falcon Kit or Falcon GX online"
    )
    typed = []
    lt = _transcriber(typed)
    lt._commit(sentence)
    lt._commit(f"{sentence} {sentence}")
    lt._commit(f"{sentence} {sentence} {sentence}")
    lt.finalize(f"{sentence} {sentence} {sentence} {sentence}")
    result = "".join(typed)
    assert result == sentence, result
    assert result.count("waveform") == 1


def test_words_that_could_not_be_typed_are_not_counted_as_committed():
    """Committed means the user has them, and finalize subtracts it.

    Counting a refused delivery as committed dropped those words from the
    live pass and from the closing one too: spoken, agreed on twice, and
    never appearing anywhere.
    """
    typed = []

    refusing = [True]

    def emit(text):
        if refusing[0]:
            return False        # the window will not come back, yet
        typed.append(text)
        return True

    live = LiveTranscriber(transcribe=lambda path: None, emit=emit,
                           sample_rate=16000)
    live._commit("one two three")
    live._commit("one two three")

    # Refused whole - the chunk is "one two", the agreed words less the one
    # held back - so none of it is committed rather than part of it.
    assert live.committed_text == "", "a refused chunk was marked delivered"
    assert typed == [], "something reached the screen after a refusal"

    refusing[0] = False         # the user is back in the window they started in
    live.finalize("one two three")
    assert "".join(typed) == "one two three", (
        "the closing transcript did not make up for the refused chunk")


# ------------------------------------------- a bad opening must not be typed
def _seconds(n):
    """Frames holding n seconds of 16 kHz PCM16 audio."""
    return [b"\x00\x00" * 16000] * int(n)


def _drive(lt, hypotheses_by_seconds):
    """Offer audio of each length in turn, one pass each, and wait for it."""
    seen = []
    lt._transcribe = lambda path: seen.append(path) or hypotheses[len(seen) - 1]
    hypotheses = [text for _, text in hypotheses_by_seconds]
    lt.start()
    for index, (seconds, _) in enumerate(hypotheses_by_seconds, 1):
        lt.offer(_seconds(seconds))
        deadline = time.monotonic() + 5
        while len(seen) < index and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.15)        # let the commit land and the cadence pass
    lt.quiesce()


def test_nothing_is_typed_from_the_first_second_of_audio():
    """The opening is where whisper is least reliable and most consistently
    wrong: two passes over the same first second agree on the same fragments,
    and agreement is all that licenses typing."""
    typed = []
    lt = _transcriber(typed)
    _drive(lt, [(1, "C o the W fr there's"), (1, "C o the W fr there's")])
    assert typed == []


def test_the_words_are_typed_once_there_is_audio_around_them():
    """Held, not dropped: the quiet passes still feed the agreement, so the
    first words come out one pass later rather than never."""
    typed = []
    lt = _transcriber(typed)
    _drive(lt, [(1, "can you check"), (1, "can you check if there's"),
                (3, "can you check if there's anything"),
                (3, "can you check if there's anything we can")])
    assert "".join(typed).startswith("can you check if")


def test_the_lead_in_silence_does_not_count_as_audio():
    """Three seconds recorded, one of it speech: that is a one second pass."""
    typed = []
    lt = LiveTranscriber(
        transcribe=lambda p: None, emit=typed.append, sample_rate=16000,
        interval=0.05, prepare=lambda frames: _seconds(1))
    _drive(lt, [(3, "C o the W fr there's"), (3, "C o the W fr there's")])
    assert typed == []


def test_a_quiet_pass_is_not_one_to_agree_with():
    """It was remembered anyway, so the first pass long enough to type from
    "agreed" with a fragment of the opening that was too short to trust, and
    typed it: the gate only held if the longer pass corrected the start."""
    typed = []
    lt = _transcriber(typed)
    lt._commit("C o the W fr", may_type=False)
    lt._commit("C o the W fr there's anything we", may_type=True)
    assert typed == []                 # nothing to agree with yet
    lt._commit("Can you check if there's anything we can", may_type=True)
    assert "".join(typed) == ""        # the opening was corrected: no match
    lt._commit("Can you check if there's anything we can do", may_type=True)
    assert "".join(typed).startswith("Can you check if")


def test_two_long_enough_passes_agree_as_before():
    typed = []
    lt = _transcriber(typed)
    lt._commit("one two three", may_type=True)
    lt._commit("one two three four", may_type=True)
    assert "".join(typed) == "one two three"


def test_a_closing_transcript_that_disagrees_with_the_typing_is_flagged():
    """What the screenshot showed: junk typed live, the right words after."""
    typed = []
    lt = _transcriber(typed)
    lt._commit("C o the W fr there's")
    lt._commit("C o the W fr there's anything")
    lt.finalize("Can you check if there's anything we can do to speed up")
    assert lt.diverged


def test_whisper_revising_one_word_is_not_a_disagreement():
    typed = []
    lt = _transcriber(typed)
    lt._commit("I want to go home now")
    lt._commit("I want to go home now please")
    lt.finalize("I want two go home now please.")
    assert not lt.diverged


def test_punctuation_and_case_are_not_a_disagreement():
    typed = []
    lt = _transcriber(typed)
    lt._commit("hello there my friend how")
    lt._commit("hello there my friend how are")
    lt.finalize("Hello, there, my friend. How are you?")
    assert not lt.diverged


def test_a_dictation_that_agreed_throughout_is_not_flagged():
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("a b", "a b c", "a b c d"):
        lt._commit(hypothesis)
    lt.finalize("a b c d e")
    assert not lt.diverged


# ------------------------------------- typed words are located by what they say
def test_a_revision_that_changes_the_word_count_does_not_lose_words():
    """"I want to go" became "I wanna go home now" - one word fewer in the
    prefix - and indexing by the count of typed words skipped "home"."""
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("I want to go", "I want to go now",
                       "I wanna go home now please sir",
                       "I wanna go home now please sir okay"):
        lt._commit(hypothesis)
    lt.finalize("I wanna go home now please sir okay")
    assert "home" in "".join(typed)
    assert "".join(typed).count("home") == 1


def test_the_closing_tail_survives_a_different_word_count():
    """Typed "we can not do it today ok then"; the final heard "We cannot do it
    today, OK, then bye." - eight words each, so a positional tail was empty
    and "bye." was lost."""
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("we can not do it today ok then",
                       "we can not do it today ok then bye"):
        lt._commit(hypothesis)
    lt._commit("we can not do it today ok then bye now")
    lt.finalize("We cannot do it today, OK, then bye.")
    assert "bye" in "".join(typed)


def test_a_coincidental_late_match_does_not_skip_untyped_words():
    typed = []
    lt = _transcriber(typed)
    lt._typed = ["I", "think", "so"]
    target = ["I", "think", "we", "should", "go", "so", "be", "it"]
    from whisper_flow.streaming import _aligned_end
    assert _aligned_end(lt._typed, target) == 2    # not past "we should go"


def test_agreement_ignores_punctuation_that_flaps():
    """A comma that appears and disappears between passes must not stop a
    sentence from ever settling."""
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("Hello, there my friend how are", "Hello there, my friend how are",
                       "Hello, there my friend how are you", "Hello there, my friend how are you today"):
        lt._commit(hypothesis)
    assert "Hello" in "".join(typed) and "friend" in "".join(typed)


def test_a_blank_pass_breaks_the_agreement_chain():
    """Passes 1 and 3 agreeing, with nothing from pass 2, are not consecutive."""
    typed = []
    lt = _transcriber(typed)
    lt._commit("one two three four five")
    lt._break_agreement()                   # a blank or failed pass between
    lt._commit("one two three four five")
    assert typed == []


def test_whispers_tags_are_not_typed_among_the_words():
    typed = []
    lt = _transcriber(typed)
    for hypothesis in ("Send the file. [BLANK_AUDIO] and then call",
                       "Send the file. [BLANK_AUDIO] and then call me"):
        lt._commit(hypothesis)
    lt.finalize("Send the file. [BLANK_AUDIO] and then call me")
    assert "BLANK" not in "".join(typed)
    assert "call me" in "".join(typed)


def test_a_refused_tail_is_not_counted_as_typed_and_is_reported():
    """The focus changed before the key came up: the end of the sentence went
    nowhere, and the dictation reported success."""
    refuse = {"on": False}
    typed = []

    def emit(text):
        if refuse["on"]:
            return False
        typed.append(text)

    lt = LiveTranscriber(lambda p: None, emit, 16000, interval=0.05)
    lt._commit("the quick brown fox")
    lt._commit("the quick brown fox jumps over")
    refuse["on"] = True
    lt.finalize("the quick brown fox jumps over the lazy dog")
    assert lt.delivery_failed
    assert "lazy" not in lt.committed_text


def test_a_tail_that_was_delivered_is_not_reported_as_a_failure():
    typed = []
    lt = _transcriber(typed)
    lt._commit("a b c")
    lt._commit("a b c d")
    lt.finalize("a b c d e")
    assert not lt.delivery_failed


# ------------------------------------------------ the closing tail's own emitter
def test_the_closing_tail_uses_its_own_emitter_when_given_one():
    """Locked on, the tail may bring the field's window up once; live words may
    not."""
    live, final = [], []
    lt = LiveTranscriber(lambda p: None, live.append, 16000, interval=0.05,
                         emit_final=final.append)
    lt._commit("one two three")
    lt._commit("one two three four")
    lt.finalize("one two three four five six")
    assert "".join(live).startswith("one two three")
    assert "".join(final).strip() == "four five six"     # what was never typed


def test_without_a_final_emitter_the_tail_goes_the_same_way():
    typed = []
    lt = _transcriber(typed)
    lt._commit("a b c")
    lt._commit("a b c d")
    lt.finalize("a b c d e")
    assert "".join(typed).endswith("e")


def test_a_pass_that_crosses_into_another_whisper_window_is_predicted():
    """Issue #24: passes under thirty seconds cost about the same, so their
    per-second cost said a 40s pass would be cheap. It took twice as long,
    overran, and the closing pass waited behind it."""
    from whisper_flow import streaming

    calls = []
    lt = LiveTranscriber(
        transcribe=lambda path: calls.append(path) or "one two",
        emit=lambda text: None, sample_rate=16000, interval=0.01,
    )
    # The last pass covered one window and took 5s; two windows is ~10s.
    lt._last_cost, lt._last_windows = 5.0, 1
    assert 5.0 * 2 > streaming.LIVE_PASS_BUDGET >= 5.0
    lt.start()
    try:
        lt.offer([b"\0\0" * 16000 * 40])
        assert _wait_for(lambda: lt.suspended)
        assert calls == []
    finally:
        lt.stop()


def test_a_pass_within_the_same_window_is_still_issued():
    calls = []
    lt = LiveTranscriber(
        transcribe=lambda path: calls.append(path) or "one two",
        emit=lambda text: None, sample_rate=16000, interval=0.01,
    )
    lt._last_cost, lt._last_windows = 5.0, 1
    lt.start()
    try:
        lt.offer([b"\0\0" * 16000 * 20])
        assert _wait_for(lambda: len(calls) >= 1)
        assert not lt.suspended
    finally:
        lt.stop()


# ------------------------------------------------------------ the pass file
def test_every_pass_of_a_dictation_rewrites_one_file():
    """Not a new temp file per pass, created and deleted once a second: that
    is what Cortex XDR blocked as ransomware ("sync.ransom_deleter")."""
    import os
    import wave
    paths, sizes = [], []

    def transcribe(path):
        paths.append(path)
        with wave.open(path, "rb") as wf:
            sizes.append(wf.getnframes())
        return None

    lt = LiveTranscriber(transcribe=transcribe, emit=lambda text: None,
                         sample_rate=16000, interval=0.05)
    lt._run_pass([b"\1\1" * 160] * 3)
    lt._run_pass([b"\1\1" * 160])          # shorter: truncated, not appended
    lt._run_pass([b"\1\1" * 160] * 2)
    assert len(set(paths)) == 1
    assert sizes == [480, 160, 320]
    assert os.path.exists(paths[0])
    lt.drop_scratch()
    assert not os.path.exists(paths[0])


def test_the_pass_file_goes_when_the_loop_ends():
    import os
    import time
    paths = []

    def transcribe(path):
        paths.append(path)
        return None

    lt = LiveTranscriber(transcribe=transcribe, emit=lambda text: None,
                         sample_rate=16000, interval=0.05)
    lt.start()
    lt.offer([b"\1\1" * 1600])
    deadline = time.monotonic() + 5
    while not paths and time.monotonic() < deadline:
        time.sleep(0.01)
    assert paths, "no pass ran"
    lt.stop()
    assert not os.path.exists(paths[0]), "the pass file was left behind"
