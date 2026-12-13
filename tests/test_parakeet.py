"""Parakeet runs only in our worker; the repeat-decode step is a setting."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from whisper_flow import backend as bm
from whisper_flow.backend import PARAKEET_MODEL, LocalBackend, model_kind, model_url


@pytest.fixture
def linux_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(bm.sys, "platform", "linux")
    monkeypatch.delenv("WHISPER_FLOW_MODEL_NAME", raising=False)
    monkeypatch.delenv("WHISPER_FLOW_WORKER", raising=False)
    monkeypatch.setattr(bm, "detect_accelerator", lambda: "cpu")
    cfg = SimpleNamespace(config_dir=tmp_path, model_name="ggml-base.en-q8_0",
                          local_server_port=8082)
    return LocalBackend(cfg)


def _worker(tmp_path, monkeypatch):
    exe = tmp_path / "whisper-flow-worker"
    exe.write_text("")
    monkeypatch.setenv("WHISPER_FLOW_WORKER", str(exe))
    return exe


def _choose(backend, name):
    (Path(backend.config.config_dir) / ".env").write_text(
        f"WHISPER_FLOW_MODEL_NAME={name}\n", encoding="utf-8")


def _have(backend, *names):
    models = Path(backend.config.config_dir) / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in names:
        (models / f"{name}.bin").write_bytes(b"x" * 2048)


def test_parakeet_is_named_and_fetched_from_its_own_repository():
    assert model_kind(PARAKEET_MODEL) == "parakeet"
    assert model_kind("ggml-large-v3-turbo") == "whisper"
    assert model_url(PARAKEET_MODEL).startswith(
        "https://huggingface.co/ggml-org/parakeet-GGUF/")
    assert model_url("ggml-base.en-q8_0").endswith("/ggml-base.en-q8_0.bin")


def test_linux_runs_the_worker_only_for_parakeet(linux_backend, tmp_path, monkeypatch):
    _choose(linux_backend, "ggml-base.en-q8_0")
    assert not linux_backend.resident_available()     # no worker at all
    _worker(tmp_path, monkeypatch)
    assert not linux_backend.resident_available()     # whisper keeps the server
    _choose(linux_backend, PARAKEET_MODEL)
    assert linux_backend.resident_available()
    # And the Linux worker is a CPU build, whatever the machine has.
    assert linux_backend.installed_engine() == "cpu-resident"


def test_parakeet_is_offered_only_where_the_worker_is(linux_backend, tmp_path, monkeypatch):
    names = {row["name"] for row in linux_backend.model_inventory()}
    assert PARAKEET_MODEL not in names
    _worker(tmp_path, monkeypatch)
    names = {row["name"] for row in linux_backend.model_inventory()}
    assert PARAKEET_MODEL in names


def test_the_whisper_engines_are_never_handed_a_parakeet_model(linux_backend):
    """whisper-server and whisper-cli cannot load it; a Whisper model on disk
    stands in, the largest that does not need a GPU this machine lacks."""
    _have(linux_backend, PARAKEET_MODEL, "ggml-small.en-q8_0", "ggml-large-v3-turbo")
    assert linux_backend._for_whisper_engine(PARAKEET_MODEL) == "ggml-small.en-q8_0"
    assert linux_backend._for_whisper_engine("ggml-tiny.en-q8_0") == "ggml-tiny.en-q8_0"
    assert linux_backend._for_whisper_engine(None) is None   # not parakeet: unchanged


def test_a_failed_linux_worker_does_not_switch_on_cli_mode(linux_backend, tmp_path, monkeypatch):
    """CLI mode is the Windows answer to servers being killed; Linux just
    goes back to its whisper-server."""
    _worker(tmp_path, monkeypatch)
    _choose(linux_backend, PARAKEET_MODEL)
    _have(linux_backend, PARAKEET_MODEL)

    class Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("no worker today")

    import whisper_flow.resident as resident
    monkeypatch.setattr(resident, "ResidentWorker", Boom)
    assert linux_backend._start_resident(PARAKEET_MODEL) is None
    assert not linux_backend.cli_mode()
    assert not linux_backend.resident_available()


@pytest.mark.parametrize("mode, live, expected", [
    ("final", True, 0.0), ("final", False, 0.2),
    ("always", True, 0.2), ("always", False, 0.2),
    ("off", True, 0.0), ("off", False, 0.0),
    ("nonsense", True, 0.0), ("nonsense", False, 0.2),
])
def test_repeat_decoding_follows_the_setting(mode, live, expected):
    from whisper_flow.transcription import TranscriptionService

    service = TranscriptionService.__new__(TranscriptionService)
    service.config = SimpleNamespace(repeat_decode=mode)
    assert service.temperature_inc(live=live) == expected


def test_memory_is_named_ram_or_vram_per_model(linux_backend, tmp_path, monkeypatch):
    _worker(tmp_path, monkeypatch)
    monkeypatch.setattr(linux_backend, "_server_engine", lambda: "cpu")
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    # A CPU engine: main memory only, for every model, and no GPU badge.
    assert all(row["vram_mb"] is None and row["ram_mb"] for row in rows.values())
    assert not any(row["accelerated"] for row in rows.values())

    monkeypatch.setattr(linux_backend, "_server_engine", lambda: "cuda12")
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    # A GPU engine runs every Whisper model on the GPU, small ones included.
    assert rows["ggml-tiny.en-q8_0"]["vram_mb"] and rows["ggml-tiny.en-q8_0"]["ram_mb"]
    assert rows["ggml-tiny.en-q8_0"]["accelerated"]
    # The Linux worker is a CPU build: Parakeet uses RAM even on a GPU machine.
    assert rows[PARAKEET_MODEL]["vram_mb"] is None
    assert not rows[PARAKEET_MODEL]["accelerated"]


def test_linux_whisper_rows_keep_the_gpu_badge_while_parakeet_is_chosen(
        linux_backend, tmp_path, monkeypatch):
    # Choosing Parakeet puts the worker in front of installed_engine(), and
    # that said "cpu-resident" for every row, though a Whisper model chosen
    # next would run in the CUDA server.
    _worker(tmp_path, monkeypatch)
    _choose(linux_backend, PARAKEET_MODEL)
    monkeypatch.setattr(linux_backend, "_server_engine", lambda: "cuda12")
    rows = {row["name"]: row for row in linux_backend.model_inventory()}
    assert rows["ggml-small.en-q8_0"]["accelerated"]
    assert rows["ggml-small.en-q8_0"]["vram_mb"]
    assert not rows[PARAKEET_MODEL]["accelerated"]


def _windows(tmp_path, monkeypatch, accelerator):
    monkeypatch.setattr(bm.sys, "platform", "win32")
    monkeypatch.delenv("WHISPER_FLOW_MODEL_NAME", raising=False)
    exe = tmp_path / "bundle" / "worker" / "whisper-flow-worker.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    monkeypatch.setattr(bm, "bundled_dir", lambda: tmp_path / "bundle")
    monkeypatch.setattr(bm, "detect_accelerator", lambda: accelerator)
    cfg = SimpleNamespace(config_dir=tmp_path, model_name=PARAKEET_MODEL,
                          local_server_port=8082)
    return LocalBackend(cfg)


def test_parakeet_has_the_gpu_badge_in_the_windows_gpu_worker(tmp_path, monkeypatch):
    backend = _windows(tmp_path, monkeypatch, "cuda12")
    rows = {row["name"]: row for row in backend.model_inventory()}
    # The Windows worker is the Vulkan build: on an NVIDIA machine Parakeet
    # is on the GPU like every other model, and its row says so.
    assert rows[PARAKEET_MODEL]["accelerated"]
    assert rows[PARAKEET_MODEL]["vram_mb"]
    assert all(row["accelerated"] for row in rows.values())


def test_no_gpu_badge_where_the_windows_worker_runs_on_the_cpu(tmp_path, monkeypatch):
    backend = _windows(tmp_path, monkeypatch, "cpu")
    rows = {row["name"]: row for row in backend.model_inventory()}
    assert not any(row["accelerated"] for row in rows.values())
    assert rows[PARAKEET_MODEL]["vram_mb"] is None


def test_the_page_says_what_runs_on_the_gpu_per_model_not_only_turbo():
    """Once for the list, and again only on a model that is the exception.

    A GPU badge on every row said the same thing six times. The list's
    header names the engine; a model the engine does not run on the GPU
    (Parakeet on Linux, beside whisper models on CUDA) says "CPU" on its
    own row, which is where the badge used to be missing.
    """
    import inspect

    from whisper_flow import settings_def, settings_gtk

    source = inspect.getsource(settings_gtk)
    assert 'on_cpu=any_gpu and not item["accelerated"]' in source
    assert "engine_summary()" in inspect.getsource(
        settings_gtk.SettingsWindow._engine_suffix)
    row = {"name": PARAKEET_MODEL, "size_mb": 669}
    assert settings_def.model_facts(row, on_cpu=True).endswith(
        "· Runs on your processor")
    assert "processor" not in settings_def.model_facts(row)
