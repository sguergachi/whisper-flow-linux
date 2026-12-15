"""Audio debug captures must explain a blank whisper without filling the disk."""

import json
from pathlib import Path

import numpy as np

from whisper_flow import audio_debug


RATE = 16000


def _whisper_in_noise(seconds=2.0, speech_peak=120, noise_rms=400):
    """A buried whisper: room louder than the voice peak."""
    n = int(RATE * seconds)
    t = np.arange(n) / RATE
    noise = np.random.default_rng(0).normal(0, noise_rms, n)
    speech = np.zeros(n)
    span = (t >= 0.4) & (t < 1.4)
    speech[span] = np.sin(2 * np.pi * 220 * t[span]) * speech_peak
    return np.clip(speech + noise, -32768, 32767).astype(np.int16)


def test_analyze_flags_buried_whisper():
    samples = _whisper_in_noise()
    report = audio_debug.analyze(samples, RATE, gate_threshold=2.2)
    assert report["peak"] > 0
    text = " ".join(report["diagnosis"]).lower()
    assert any(word in text for word in ("snr", "buried", "gate", "room", "quiet"))


def test_save_and_finalize_archives_blank(tmp_path):
    samples = _whisper_in_noise()
    raw = samples.tobytes()
    dest = audio_debug.save_capture(
        tmp_path,
        rate=RATE,
        raw_untrimmed=raw,
        raw_trimmed=raw,
        sent=raw,
        floor=400.0,
        gate_threshold=2.2,
        settings={"smart_voice_amplification": True},
        mode="transcribe",
    )
    assert dest is not None
    assert (dest / "sent.wav").exists()
    assert (dest / "report.txt").exists()
    assert "diagnosis" in (dest / "report.txt").read_text(encoding="utf-8")

    fail = audio_debug.finalize_capture(
        tmp_path, transcript=None, rate=RATE)
    assert fail is not None
    assert fail.name.startswith("fail-")
    assert (fail / "report.json").exists()
    meta = json.loads((fail / "report.json").read_text(encoding="utf-8"))
    assert meta.get("transcript") in (None, "")


def test_successful_transcript_does_not_archive_fail(tmp_path):
    samples = (np.sin(2 * np.pi * 220 * np.arange(RATE) / RATE) * 8000).astype(
        np.int16)
    audio_debug.save_capture(
        tmp_path, rate=RATE,
        raw_untrimmed=samples.tobytes(),
        raw_trimmed=samples.tobytes(),
        sent=samples.tobytes(),
    )
    out = audio_debug.finalize_capture(
        tmp_path, transcript="hello world", rate=RATE)
    assert out is not None
    assert out.name == "last"
    assert not list(Path(tmp_path).glob("fail-*"))


def test_fail_ring_is_bounded(tmp_path):
    samples = _whisper_in_noise(seconds=0.5)
    raw = samples.tobytes()
    for i in range(audio_debug.MAX_FAIL_CAPTURES + 3):
        audio_debug.save_capture(
            tmp_path, rate=RATE,
            raw_untrimmed=raw, raw_trimmed=raw, sent=raw,
            mode=str(i),
        )
        audio_debug.finalize_capture(tmp_path, transcript=None, rate=RATE)
    fails = list(Path(tmp_path).glob("fail-*"))
    assert len(fails) <= audio_debug.MAX_FAIL_CAPTURES


def test_keep_sample_archives_even_a_success(tmp_path):
    """The samples library keeps successes too - that is the point of it."""
    samples = (np.sin(2 * np.pi * 220 * np.arange(RATE) / RATE) * 8000).astype(
        np.int16)
    audio_debug.save_capture(
        tmp_path, rate=RATE,
        raw_untrimmed=samples.tobytes(),
        raw_trimmed=samples.tobytes(),
        sent=samples.tobytes(),
    )
    out = audio_debug.finalize_capture(
        tmp_path, transcript="hello world", rate=RATE, keep_sample=True)
    assert out is not None
    kept = list(audio_debug.samples_dir(tmp_path).glob("sample-*"))
    assert len(kept) == 1
    report = (kept[0] / "report.json").read_text(encoding="utf-8")
    assert '"transcript": "hello world"' in report
    # No fail archive for a successful capture.
    assert not list(Path(tmp_path).glob("fail-*"))


def test_keep_sample_off_archives_nothing(tmp_path):
    samples = _whisper_in_noise(seconds=0.5)
    raw = samples.tobytes()
    audio_debug.save_capture(
        tmp_path, rate=RATE,
        raw_untrimmed=raw, raw_trimmed=raw, sent=raw,
    )
    audio_debug.finalize_capture(tmp_path, transcript="hi", rate=RATE)
    assert not list(audio_debug.samples_dir(tmp_path).glob("sample-*"))


def test_sample_library_is_bounded(tmp_path):
    samples = _whisper_in_noise(seconds=0.5)
    raw = samples.tobytes()
    for i in range(audio_debug.MAX_SAMPLE_CAPTURES + 3):
        audio_debug.save_capture(
            tmp_path, rate=RATE,
            raw_untrimmed=raw, raw_trimmed=raw, sent=raw,
            mode=str(i),
        )
        audio_debug.finalize_capture(
            tmp_path, transcript=f"t{i}", rate=RATE, keep_sample=True)
    kept = list(audio_debug.samples_dir(tmp_path).glob("sample-*"))
    assert len(kept) <= audio_debug.MAX_SAMPLE_CAPTURES


def test_a_capture_written_in_the_background_is_there_for_its_readers(
        tmp_path, monkeypatch):
    """#24: the capture moved off the path to the closing pass. Whatever reads
    the folder - finalize, the retries, Copy log - must still find this
    recording's capture, not the previous one or none."""
    import threading

    gate = threading.Event()
    real = audio_debug.save_capture

    def slow(*args, **kwargs):
        gate.wait(5)                 # an endpoint scanner holding the files
        return real(*args, **kwargs)

    monkeypatch.setattr(audio_debug, "save_capture", slow)
    raw = _whisper_in_noise().tobytes()
    audio_debug.save_capture_in_background(
        tmp_path, rate=RATE, raw_untrimmed=raw, raw_trimmed=raw, sent=raw)
    assert not (audio_debug.last_dir(tmp_path) / ".meta.json").exists()
    threading.Timer(0.1, gate.set).start()
    audio_debug.finalize_capture(tmp_path, transcript="hello", rate=RATE)
    meta = json.loads(
        (audio_debug.last_dir(tmp_path) / ".meta.json").read_text("utf-8"))
    assert meta["transcript"] == "hello"


def _save(tmp_path, **extra):
    raw = _whisper_in_noise().tobytes()
    return audio_debug.save_capture(
        tmp_path, rate=RATE, raw_untrimmed=raw, raw_trimmed=raw, sent=raw,
        floor=400.0, gate_threshold=2.2, mode="transcribe", **extra)


def test_retaining_is_off_unless_asked_for():
    class Cfg:
        keep_debug_audio = False
        keep_all_captures = False

    cfg = Cfg()
    assert not audio_debug.retaining(cfg)
    cfg.keep_debug_audio = True
    assert audio_debug.retaining(cfg)
    cfg.keep_debug_audio = False
    cfg.keep_all_captures = True
    assert audio_debug.retaining(cfg)


def test_the_app_keeps_no_recording_by_default():
    from whisper_flow.config import Config

    assert Config.model_fields["keep_debug_audio"].default is False
    assert not audio_debug.retaining(Config(config_dir=Path("unused")))


def test_a_capture_that_is_not_retained_is_gone_when_the_dictation_ends(tmp_path):
    dest = _save(tmp_path, retain=False)
    # The retries re-read it while the dictation runs.
    assert (dest / "sent.wav").exists()

    out = audio_debug.finalize_capture(
        tmp_path, transcript="private words", rate=RATE, retain=False)

    assert out is None
    assert not audio_debug.last_dir(tmp_path).exists()
    assert not list(tmp_path.rglob("*.wav"))
    assert not list(tmp_path.glob("audio-debug/fail-*"))


def test_a_blank_capture_is_not_archived_when_not_retained(tmp_path):
    _save(tmp_path, retain=False)
    audio_debug.finalize_capture(
        tmp_path, transcript=None, rate=RATE, retain=False)
    assert not list(tmp_path.rglob("*.wav"))
    assert not list(tmp_path.glob("audio-debug/fail-*"))


def test_the_measurements_survive_but_not_the_words(tmp_path):
    _save(tmp_path, retain=False)
    audio_debug.finalize_capture(
        tmp_path, transcript="secret sentence", rate=RATE, retain=False)
    text = audio_debug.last_report_text()
    assert text and "raw (untrimmed)" in text
    assert "secret sentence" not in text
    assert "15 chars" in text


def test_a_retained_capture_stays_as_before(tmp_path):
    _save(tmp_path)
    out = audio_debug.finalize_capture(
        tmp_path, transcript="kept words", rate=RATE)
    assert out is not None
    assert (audio_debug.last_dir(tmp_path) / "sent.wav").exists()
    assert "kept words" in (
        audio_debug.last_dir(tmp_path) / "report.txt").read_text("utf-8")


def test_purge_removes_old_recordings_but_not_the_samples(tmp_path):
    _save(tmp_path)
    audio_debug.finalize_capture(tmp_path, transcript=None, rate=RATE)
    sample = audio_debug.samples_dir(tmp_path) / "sample-1"
    sample.mkdir(parents=True)
    (sample / "sent.wav").write_bytes(b"x")
    assert list(tmp_path.glob("audio-debug/fail-*"))

    audio_debug.purge(tmp_path)

    assert not audio_debug.last_dir(tmp_path).exists()
    assert not list(tmp_path.glob("audio-debug/fail-*"))
    assert (sample / "sent.wav").exists()
