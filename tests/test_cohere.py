"""Cohere Transcribe runs only in a worker of its own, on transcribe.cpp."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper_flow import backend as bm
from whisper_flow import settings_def
from whisper_flow.backend import (COHERE_MODEL, COHERE_NANO_MODEL, PARAKEET_MODEL,
                                  LocalBackend, model_kind, model_url)


@pytest.fixture
def linux_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(bm.sys, "platform", "linux")
    monkeypatch.delenv("WHISPER_FLOW_MODEL_NAME", raising=False)
    monkeypatch.delenv("WHISPER_FLOW_WORKER", raising=False)
    monkeypatch.delenv("WHISPER_FLOW_COHERE_WORKER", raising=False)
    monkeypatch.setattr(bm, "detect_accelerator", lambda: "cpu")
    cfg = SimpleNamespace(config_dir=tmp_path, model_name="ggml-base.en-q8_0",
                          local_server_port=8082)
    return LocalBackend(cfg)


def _workers(tmp_path, monkeypatch, cohere=True):
    """The Whisper/Parakeet worker, and the Cohere one unless told not to."""
    whisper = tmp_path / "whisper-flow-worker"
    whisper.write_text("")
    monkeypatch.setenv("WHISPER_FLOW_WORKER", str(whisper))
    if cohere:
        exe = tmp_path / "whisper-flow-cohere-worker"
        exe.write_text("")
        monkeypatch.setenv("WHISPER_FLOW_COHERE_WORKER", str(exe))
        return exe
    return None


def _choose(backend, name):
    (Path(backend.config.config_dir) / ".env").write_text(
        f"WHISPER_FLOW_MODEL_NAME={name}\n", encoding="utf-8")


def _have(backend, *names):
    models = Path(backend.config.config_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in names:
        (models / f"{name}.bin").write_bytes(b"x" * 2048)


def test_cohere_is_its_own_kind_fetched_from_transcribe_cpp_ggufs():
    for name in (COHERE_MODEL, COHERE_NANO_MODEL):
        assert model_kind(name) == "cohere"
        url = model_url(name)
        assert url.startswith("https://huggingface.co/handy-computer/cohere-transcribe-2.0")
        assert url.endswith(f"/{name}.gguf")
    assert model_kind(PARAKEET_MODEL) == "parakeet"


def test_each_kind_finds_its_own_worker(linux_backend, tmp_path, monkeypatch):
    exe = _workers(tmp_path, monkeypatch)
    assert linux_backend.worker_exe("cohere") == exe
    assert linux_backend.worker_exe().name == "whisper-flow-worker"
    assert linux_backend.worker_exe("parakeet").name == "whisper-flow-worker"


def test_the_bundled_cohere_worker_sits_beside_the_other(tmp_path, monkeypatch):
    monkeypatch.setattr(bm.sys, "platform", "win32")
    monkeypatch.delenv("WHISPER_FLOW_WORKER", raising=False)
    monkeypatch.delenv("WHISPER_FLOW_COHERE_WORKER", raising=False)
    exe = tmp_path / "bundle" / "worker" / "whisper-flow-cohere-worker.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setattr(bm, "bundled_dir", lambda: tmp_path / "bundle")
    backend = LocalBackend(SimpleNamespace(config_dir=tmp_path, model_name=COHERE_MODEL,
                                           local_server_port=8082))
    assert backend.worker_exe("cohere") == exe
    assert backend.worker_exe() is None


def test_linux_runs_a_cohere_model_in_the_worker(linux_backend, tmp_path, monkeypatch):
    _workers(tmp_path, monkeypatch)
    _choose(linux_backend, "ggml-base.en-q8_0")
    assert not linux_backend.resident_available()     # whisper keeps the server
    _choose(linux_backend, COHERE_MODEL)
    assert linux_backend.resident_available()
    assert linux_backend.installed_engine() == "cpu-resident"
    assert not linux_backend.model_on_gpu(COHERE_MODEL)


def test_no_cohere_worker_means_no_cohere_rows_and_no_resident(linux_backend, tmp_path,
                                                                monkeypatch):
    """An install with the Parakeet worker but not the Cohere one - an older
    bundle, a hand-built worker - neither offers Cohere nor tries to run it."""
    _workers(tmp_path, monkeypatch, cohere=False)
    names = {row["name"] for row in linux_backend.model_inventory()}
    assert PARAKEET_MODEL in names
    assert not names & {COHERE_MODEL, COHERE_NANO_MODEL}
    _choose(linux_backend, COHERE_NANO_MODEL)
    assert not linux_backend.resident_available()


def test_cohere_is_offered_where_its_worker_is(linux_backend, tmp_path, monkeypatch):
    _workers(tmp_path, monkeypatch)
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    assert rows[COHERE_MODEL]["size_mb"] == 1405
    assert rows[COHERE_NANO_MODEL]["size_mb"] == 528
    assert not rows[COHERE_MODEL]["gpu_only"]


def test_the_list_recommends_the_cohere_nano_where_it_can_run(linux_backend, tmp_path,
                                                              monkeypatch):
    monkeypatch.setattr(bm, "usable_cores", lambda: 6)
    monkeypatch.setattr(bm, "total_ram_gb", lambda: 16)
    monkeypatch.setattr(bm, "available_ram_gb", lambda: 16)
    _workers(tmp_path, monkeypatch, cohere=False)
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    assert rows[PARAKEET_MODEL]["recommended"]
    _workers(tmp_path, monkeypatch)
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    assert [name for name, row in rows.items() if row["recommended"]] == [COHERE_NANO_MODEL]


def test_the_whisper_engines_are_never_handed_a_cohere_model(linux_backend):
    _have(linux_backend, COHERE_MODEL, "ggml-medium.en-q8_0")
    assert linux_backend._for_whisper_engine(COHERE_MODEL) == "ggml-medium.en-q8_0"
    assert linux_backend._for_whisper_engine(COHERE_NANO_MODEL) == "ggml-medium.en-q8_0"


def test_the_cohere_worker_is_started_for_a_cohere_model(linux_backend, tmp_path,
                                                         monkeypatch):
    exe = _workers(tmp_path, monkeypatch)
    (tmp_path / "reference.wav").write_bytes(b"")
    _choose(linux_backend, COHERE_MODEL)
    _have(linux_backend, COHERE_MODEL)
    started = []

    class Worker:
        def __init__(self, exe, model, *a, kind="whisper", **k):
            started.append((exe, Path(model).name, kind))
            self.process = SimpleNamespace(pid=1, poll=lambda: None)
            self.alive = True

        def verify_reference(self, path, passes=2):
            return [0.0] * passes

    import whisper_flow.resident as resident
    monkeypatch.setattr(resident, "ResidentWorker", Worker)
    assert linux_backend._start_resident(COHERE_MODEL) is not None
    assert started == [(exe, f"{COHERE_MODEL}.bin", "cohere")]


def test_cohere_rows_say_what_they_are():
    for name, title in ((COHERE_MODEL, "Cohere Transcribe 2"),
                        (COHERE_NANO_MODEL, "Cohere Transcribe 2 Nano")):
        assert settings_def.model_title(name) == title
        row = {"name": name, "size_mb": bm.MODELS[name][0], "accelerated": False}
        assert settings_def.model_facts(row).startswith("14 languages · ")
    # The 2B alone is the most accurate in the list; the Nano trails it on
    # every set Cohere publishes, and is ranked a step under.
    accuracy = {name: settings_def.model_traits({"name": name})[1]
                for name in bm.MODELS if settings_def.model_traits({"name": name})}
    assert accuracy[COHERE_MODEL] == 5
    assert [n for n, a in accuracy.items() if a == 5] == [COHERE_MODEL]
    assert accuracy[COHERE_NANO_MODEL] == 4
    # The 2B is the slower of the two on a processor; the Nano keeps pace
    # with the fastest in the list.
    assert (settings_def.model_traits({"name": COHERE_MODEL})[0]
            < settings_def.model_traits({"name": COHERE_NANO_MODEL})[0] == 5)
