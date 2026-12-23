"""Tests for the managed speech engine and the first-run setup decision."""

import sys
import types
from pathlib import Path

import pytest

from whisper_flow import backend as backend_module
from whisper_flow.backend import MODELS, LocalBackend, _stage, recommended_model


class FakeConfig:
    def __init__(self, config_dir, model_name="ggml-small.en-q8_0"):
        self.config_dir = config_dir
        self.model_name = model_name
        self.local_server_port = 18080


@pytest.fixture
def config(tmp_path):
    return FakeConfig(tmp_path)


@pytest.fixture
def local_backend(config):
    return LocalBackend(config)


def _install_engine(backend, config):
    """Pretend a downloaded engine and model exist."""
    exe = Path(config.config_dir) / "runtime" / backend._exe_name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("")
    model = Path(config.config_dir) / "models" / f"{config.model_name}.bin"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("")


# --------------------------------------------------------------- model choice
def _machine(monkeypatch, cores, ram, free=None, vram=8.0):
    monkeypatch.setattr(backend_module, "usable_cores", lambda: cores)
    monkeypatch.setattr(backend_module, "total_ram_gb", lambda: ram)
    # Free memory defaults to the total: these tests size the machine, and
    # must not depend on how busy the one running them happens to be.
    monkeypatch.setattr(backend_module, "available_ram_gb",
                        lambda: ram if free is None else free)
    monkeypatch.setattr(backend_module, "gpu_vram_gb", lambda: vram)


def test_a_gpu_too_small_for_turbo_is_sized_as_a_cpu(monkeypatch):
    """2GB of video memory cannot hold turbo beside the desktop."""
    _machine(monkeypatch, 8, 32, vram=2.0)
    assert recommended_model("cuda12") == "ggml-small.en-q8_0"
    _machine(monkeypatch, 8, 32, vram=4.0)      # the A1000 laptop
    assert recommended_model("cuda12") == "ggml-large-v3-turbo"
    _machine(monkeypatch, 8, 32, vram=0.0)      # nvidia-smi would not say
    assert recommended_model("cuda12") == "ggml-large-v3-turbo"


def test_parakeet_is_recommended_on_a_cpu_where_the_worker_is(monkeypatch):
    p = backend_module.PARAKEET_MODEL
    _machine(monkeypatch, 4, 16)
    assert recommended_model("cpu", parakeet=True) == p
    assert recommended_model("cpu") == "ggml-base.en-q8_0"   # no worker
    _machine(monkeypatch, 8, 32, vram=2.0)
    assert recommended_model("cuda12", parakeet=True) == p
    # A capable GPU keeps turbo, the tier above it.
    _machine(monkeypatch, 8, 32, vram=8.0)
    assert recommended_model("cuda12", parakeet=True) == "ggml-large-v3-turbo"
    # Too little free memory right now, or too few cores: the Whisper tiers.
    _machine(monkeypatch, 8, 16, free=1.2)
    assert recommended_model("cpu", parakeet=True) == "ggml-small.en-q8_0"
    _machine(monkeypatch, 2, 16)
    assert recommended_model("cpu", parakeet=True) == "ggml-base.en-q8_0"


def test_the_cohere_nano_is_recommended_wherever_its_worker_is(monkeypatch):
    """Never the full Cohere 2, however much there is to spare."""
    nano = backend_module.COHERE_NANO_MODEL
    for cores, ram in ((2, 16), (4, 8), (8, 4), (16, 64)):
        _machine(monkeypatch, cores, ram)
        assert recommended_model("cpu", parakeet=True, cohere=True) == nano
    # Ahead of turbo too: more accurate, and it keeps up on the GPU worker
    # and on a CPU alike.
    _machine(monkeypatch, 8, 32, vram=8.0)
    assert recommended_model("cuda12", parakeet=True, cohere=True) == nano
    # No worker for it: the tiers it would have replaced.
    assert recommended_model("cuda12", parakeet=True) == "ggml-large-v3-turbo"


def test_less_to_spare_recommends_a_lighter_model(monkeypatch):
    """Too little even for the Nano, or one core: what fits, the tiers
    below it."""
    for free in (16.0, 2.3, 1.2):
        _machine(monkeypatch, 8, 16, free=free)
        assert recommended_model("cuda12", parakeet=True, cohere=True) == \
            backend_module.COHERE_NANO_MODEL, free
    _machine(monkeypatch, 8, 16, free=1.0)          # 0.75GB x 1.5 headroom
    assert recommended_model("cuda12", parakeet=True, cohere=True) == \
        "ggml-large-v3-turbo"
    assert recommended_model("cpu", parakeet=True, cohere=True) == \
        "ggml-small.en-q8_0"
    _machine(monkeypatch, 1, 16)
    assert recommended_model("cpu", cohere=True) == "ggml-base.en-q8_0"
    _machine(monkeypatch, 8, 3)
    assert recommended_model("cpu", cohere=True) == "ggml-base.en-q8_0"


def test_the_running_models_memory_counts_as_free(monkeypatch):
    """Free memory is read with the app's model loaded; switching hands it
    back. The Nano running in 0.75GB on a machine with 0.7GB left is a
    machine with room for the Nano."""
    nano = backend_module.COHERE_NANO_MODEL
    _machine(monkeypatch, 8, 16, free=0.7)
    assert recommended_model("cpu", cohere=True) != nano
    assert recommended_model("cpu", cohere=True, held_gb=0.75) == nano
    # Free memory it will not report stays "will not say", not 0.75GB.
    _machine(monkeypatch, 8, 16, free=0.0)
    monkeypatch.setattr(backend_module, "available_ram_gb", lambda: 0.0)
    assert recommended_model("cpu", cohere=True, held_gb=0.75) == nano


def test_the_inventory_credits_the_running_models_memory(monkeypatch,
                                                         tmp_path):
    from whisper_flow import restart
    from whisper_flow.backend import LocalBackend
    c = backend_module.COHERE_MODEL
    on_gpu = {c: False}
    monkeypatch.setattr(restart, "daemon_pid", lambda: 4242)
    assert LocalBackend._memory_held_gb(c, on_gpu) == 1.59
    assert LocalBackend._memory_held_gb(c, {c: True}) == 0.56
    assert LocalBackend._memory_held_gb("hand-placed", on_gpu) == 0.0
    assert LocalBackend._memory_held_gb(None, on_gpu) == 0.0
    monkeypatch.setattr(restart, "daemon_pid", lambda: None)
    assert LocalBackend._memory_held_gb(c, on_gpu) == 0.0


def test_a_busy_machine_steps_down_to_what_fits_in_free_memory(monkeypatch):
    _machine(monkeypatch, 8, 32, free=0.6)      # small needs ~0.8GB free
    assert recommended_model("cpu") == "ggml-base.en-q8_0"
    _machine(monkeypatch, 8, 32, free=0.2)
    assert recommended_model("cpu") == "ggml-base.en-q8_0"


def test_tiny_is_no_longer_offered_but_still_runs(tmp_path):
    """Whoever chose it keeps it, by name, until they pick another."""
    from whisper_flow import settings_def
    tiny = "ggml-tiny.en-q8_0"
    assert tiny not in MODELS
    backend = LocalBackend(FakeConfig(tmp_path))
    assert tiny not in [row["name"] for row in backend.model_inventory()]
    path = backend.model_path(tiny)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    (tmp_path / ".env").write_text(f"WHISPER_FLOW_MODEL_NAME={tiny}\n")
    row = backend.model_inventory()[0]
    assert row["name"] == tiny and row["current"] and not row["recommended"]
    assert settings_def.model_title(tiny) == "Tiny"


def test_the_models_are_listed_in_tier_order():
    assert list(MODELS)[:5] == ["ggml-large-v3-turbo",
                                backend_module.COHERE_MODEL,
                                backend_module.PARAKEET_MODEL,
                                backend_module.COHERE_NANO_MODEL,
                                "ggml-medium.en-q8_0"]


def test_a_cuda_machine_gets_the_large_model(monkeypatch):
    _machine(monkeypatch, 2, 4)             # ignored entirely on a GPU
    assert recommended_model("cuda12") == "ggml-large-v3-turbo"
    assert recommended_model("cuda11") == "ggml-large-v3-turbo"


def test_a_workstation_cpu_gets_small(monkeypatch):
    _machine(monkeypatch, 8, 32)
    assert recommended_model("cpu") == "ggml-small.en-q8_0"


def test_a_typical_laptop_gets_base(monkeypatch):
    """The common case: four real cores, 16GB. small.en would fall behind."""
    _machine(monkeypatch, 4, 16)
    assert recommended_model("cpu") == "ggml-base.en-q8_0"


def test_a_thin_laptop_gets_base(monkeypatch):
    _machine(monkeypatch, 2, 8)
    assert recommended_model("cpu") == "ggml-base.en-q8_0"


def test_an_8gb_laptop_is_not_asked_to_hold_small_en(monkeypatch):
    """350MB resident for as long as the daemon runs is a lot on 8GB."""
    _machine(monkeypatch, 7, 8)
    assert recommended_model("cpu") == "ggml-small.en-q8_0"
    _machine(monkeypatch, 7, 6)
    assert recommended_model("cpu") == "ggml-base.en-q8_0"


def test_a_memory_starved_machine_gets_base_however_many_cores(monkeypatch):
    _machine(monkeypatch, 16, 3)
    assert recommended_model("cpu") == "ggml-base.en-q8_0"


def test_the_bundled_model_runs_on_the_weakest_machine_we_target(monkeypatch):
    """Whatever CI bundles has to be right everywhere; base.en is that model."""
    from whisper_flow.config import Config

    bundled = Config().model_name
    assert bundled == "ggml-base.en-q8_0"
    # Never larger than what the tiers would pick for a modest laptop.
    _machine(monkeypatch, 4, 8)
    assert MODELS[bundled][0] <= MODELS[recommended_model("cpu")][0]


def test_unknown_memory_does_not_force_the_smallest_model(monkeypatch):
    """A platform that will not report RAM should not be punished for it."""
    _machine(monkeypatch, 8, 0.0)
    assert recommended_model("cpu") == "ggml-small.en-q8_0"


def test_every_recommendation_is_a_model_we_can_actually_fetch(monkeypatch):
    for cores, ram in ((16, 32), (8, 16), (4, 16), (2, 8), (1, 2), (32, 4)):
        _machine(monkeypatch, cores, ram)
        assert recommended_model("cpu") in backend_module.MODELS
    assert recommended_model("cuda12") in backend_module.MODELS


# ------------------------------------------------------------------- threads
def _cpus(monkeypatch, logical, physical):
    monkeypatch.setattr(backend_module.os, "cpu_count", lambda: logical)
    monkeypatch.delattr(backend_module.os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(backend_module, "_physical_cores", lambda _: physical)


def test_threads_match_the_physical_cores(monkeypatch):
    """One thread per real core is where the encoder measured fastest."""
    _cpus(monkeypatch, 16, 8)
    assert backend_module.usable_cores() == 8

    _cpus(monkeypatch, 12, 6)
    assert backend_module.usable_cores() == 6

    _cpus(monkeypatch, 4, 2)
    assert backend_module.usable_cores() == 2

    _cpus(monkeypatch, 2, 1)
    assert backend_module.usable_cores() == 2        # never below 2


def test_threads_never_run_away_on_a_large_machine(monkeypatch):
    """Oversubscription does not degrade gently: 12 threads on 6 cores was 20x."""
    _cpus(monkeypatch, 128, 64)
    assert backend_module.usable_cores() == 8


def test_threads_respect_a_narrowed_affinity(monkeypatch):
    """A cgroup or taskset limit outranks however many cores the box has."""
    # raising=: sched_getaffinity does not exist off Linux to be patched.
    monkeypatch.setattr(backend_module.os, "sched_getaffinity",
                        lambda _: {0, 1, 2}, raising=False)
    monkeypatch.setattr(backend_module, "_physical_cores", lambda _: 8)
    assert backend_module.usable_cores() == 3


def test_smt_siblings_are_counted_out_where_the_topology_is_unreadable(monkeypatch):
    """Off Linux there is no topology to read, so halving is the assumption."""
    monkeypatch.setattr(backend_module.sys, "platform", "win32")
    assert backend_module._physical_cores(16) == 8
    assert backend_module._physical_cores(1) == 1    # never zero


def test_threads_survive_a_platform_that_will_not_say(monkeypatch):
    monkeypatch.setattr(backend_module.os, "cpu_count", lambda: None)
    monkeypatch.delattr(backend_module.os, "sched_getaffinity", raising=False)
    assert backend_module.usable_cores() == 4


# ------------------------------------------------------------------- progress
def test_stage_binds_a_name_and_passes_the_fraction():
    seen = []
    _stage(lambda name, fraction: seen.append((name, fraction)), "model")(0.5)
    assert seen == [("model", 0.5)]


def test_stage_is_none_without_a_callback():
    assert _stage(None, "model") is None


def test_download_reports_progress_and_never_leaves_a_partial_file(
        tmp_path, monkeypatch):
    """A failed download must not leave something that looks installed."""
    class Response:
        headers = {"Content-Length": "3"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _size):
            raise OSError("connection reset")

    monkeypatch.setattr(backend_module.urllib.request, "urlopen",
                        lambda *a, **k: Response())
    dest = tmp_path / "model.bin"
    with pytest.raises(OSError):
        backend_module._download("http://example.invalid/m", dest)
    assert not dest.exists()


# ---------------------------------------------------------------- setup gate
def test_setup_is_needed_when_nothing_is_installed(local_backend):
    assert local_backend.setup_reason() == "missing"


def test_no_setup_prompt_when_installed_without_a_gpu(
        local_backend, config, monkeypatch):
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    assert local_backend.setup_reason() is None


def test_gpu_upgrade_is_offered_once_then_never_again(
        local_backend, config, monkeypatch):
    """Downloading 1.6GB unasked is not on; nagging every sign-in is not either."""
    monkeypatch.setattr(sys, "platform", "win32")   # before _exe_name is read
    bundled = Path(config.config_dir) / "bundled"
    (bundled / "models").mkdir(parents=True)
    (bundled / "models" / "ggml-small.en.bin").write_text("")
    (bundled / "engine").mkdir()
    (bundled / "engine" / local_backend._exe_name).write_text("")
    monkeypatch.setattr(backend_module, "bundled_dir", lambda: bundled)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")

    assert local_backend.setup_reason() == "gpu"
    local_backend.mark_setup_seen()
    assert local_backend.setup_reason() is None


def test_downloaded_engine_wins_over_the_bundled_one(
        local_backend, config, monkeypatch):
    """The downloaded engine only exists because it is the better one."""
    bundled = Path(config.config_dir) / "bundled"
    (bundled / "engine").mkdir(parents=True)
    (bundled / "engine" / local_backend._exe_name).write_text("bundled")
    monkeypatch.setattr(backend_module, "bundled_dir", lambda: bundled)
    assert local_backend.server_exe.parent == bundled / "engine"

    _install_engine(local_backend, config)
    assert local_backend.server_exe.parent == Path(config.config_dir) / "runtime"


def test_a_downloaded_model_beats_the_bundled_one_without_a_config_reload(
        local_backend, config, monkeypatch):
    """pydantic resolves .env once at import, so the choice cannot live there."""
    bundled = Path(config.config_dir) / "bundled"
    (bundled / "models").mkdir(parents=True)
    (bundled / "models" / "ggml-small.en-q8_0.bin").write_text("")
    monkeypatch.setattr(backend_module, "bundled_dir", lambda: bundled)
    assert local_backend.working_model() == "ggml-small.en-q8_0"

    downloaded = Path(config.config_dir) / "models"
    downloaded.mkdir(parents=True)
    (downloaded / "ggml-large-v3-turbo.bin").write_text("")
    # config.model_name still says small.en, and is deliberately ignored.
    assert local_backend.working_model() == "ggml-large-v3-turbo"


def test_the_configured_model_wins_among_several_downloads(local_backend, config):
    downloaded = Path(config.config_dir) / "models"
    downloaded.mkdir(parents=True)
    for name in ("ggml-large-v3-turbo", "ggml-base.en-q8_0", "ggml-small.en-q8_0"):
        (downloaded / f"{name}.bin").write_text("")
    config.model_name = "ggml-base.en-q8_0"
    assert local_backend.working_model() == "ggml-base.en-q8_0"


def test_linux_installs_the_cpu_tarball(local_backend, monkeypatch):
    """Laptops without CUDA are the point; Linux must not be a dead end."""
    monkeypatch.setattr(sys, "platform", "linux")
    assert backend_module._server_archive("cpu") == "whisper-bin-ubuntu-x64.tar.gz"
    # An NVIDIA card changes nothing: upstream ships no Linux CUDA asset.
    assert backend_module._server_archive("cuda12") == "whisper-bin-ubuntu-x64.tar.gz"


def test_windows_picks_the_engine_matching_the_driver(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    assert "cuda-12.4" in backend_module._server_archive("cuda12")
    assert "cuda-11.8" in backend_module._server_archive("cuda11")
    assert backend_module._server_archive("cpu") == "whisper-blas-bin-x64.zip"


def test_no_gpu_upgrade_is_offered_on_linux_without_a_toolkit(
        local_backend, config, monkeypatch):
    """No nvcc, no build, no offer: there is nothing to build the engine with."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit", lambda: None)
    assert backend_module.wanted_engine("cuda12") == "cpu"
    _install_engine(local_backend, config)
    assert local_backend.needs_gpu_upgrade() is False
    assert local_backend.setup_reason() is None


def test_linux_with_a_toolkit_is_offered_the_gpu_engine(
        local_backend, config, monkeypatch):
    """The source-built engine is a real offer wherever it can be built."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit",
                        lambda: "/opt/cuda/bin/nvcc")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "/usr/bin/cmake")
    assert backend_module.wanted_engine("cuda12") == "cuda12"
    _install_engine(local_backend, config)
    assert local_backend.needs_gpu_upgrade() is True
    assert local_backend.setup_reason() == "gpu"


def test_linux_without_cmake_is_not_offered_the_gpu_engine(
        local_backend, config, monkeypatch):
    """The toolkit alone cannot compile anything."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit",
                        lambda: "/opt/cuda/bin/nvcc")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: None)
    _install_engine(local_backend, config)
    assert local_backend.needs_gpu_upgrade() is False


# ------------------------------------------------------- Linux source build
def test_linux_builds_the_cuda_engine_from_source(
        local_backend, config, monkeypatch):
    """Upstream ships no Linux CUDA binary, so the engine is compiled."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit",
                        lambda: "/opt/cuda/bin/nvcc")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "/usr/bin/cmake")

    runtime = Path(config.config_dir) / "runtime"
    src = runtime / "whisper.cpp-src"
    src.mkdir(parents=True)
    (src / "CMakeLists.txt").write_text("")
    (src / ".whisper-cpp-version").write_text(
        backend_module.WHISPER_CPP_RELEASE, encoding="utf-8")

    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        if "--build" in cmd:
            built = runtime / "whisper.cpp-build" / "bin" / "whisper-server"
            built.parent.mkdir(parents=True, exist_ok=True)
            built.write_text("")
            # The real build links these out of its own bin directory.
            (built.parent / "libggml-cuda.so").write_text("")
            (built.parent / "libwhisper.so").write_text("")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    monkeypatch.setattr(backend_module.subprocess, "run", fake_run)
    monkeypatch.setattr(backend_module, "_download", fake_download)

    assert local_backend.install("ggml-large-v3-turbo") is True
    assert (runtime / "cuda" / local_backend._exe_name).exists()
    assert (runtime / "cuda" / "libggml-cuda.so").exists(), (
        "the engine's libraries must come with it, or it dies with the "
        "build tree")
    assert local_backend.installed_engine() == "cuda12"
    assert local_backend.engine_is_gpu()

    configure, build = calls[:2]
    assert "-DGGML_CUDA=ON" in configure
    assert "-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc" in configure
    assert configure[0] == "/usr/bin/cmake"
    assert build[1] == "--build"
    assert "--target" in build and "whisper-server" in build


def test_linux_without_a_toolkit_falls_back_to_the_cpu_engine(
        local_backend, config, monkeypatch):
    """No nvcc means nothing to build the engine with, so Linux stays CPU."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit", lambda: None)
    assert backend_module.wanted_engine("cuda12") == "cpu"
    _install_engine(local_backend, config)
    assert local_backend.needs_gpu_upgrade() is False
    assert local_backend.setup_reason() is None


def test_linux_cuda_install_without_a_toolkit_installs_the_cpu_engine(
        local_backend, config, monkeypatch):
    """The CPU fallback is a working engine, not an error."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit", lambda: None)

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)
    assert local_backend.install("ggml-large-v3-turbo") is True
    assert local_backend.installed_engine() == "cpu"


def test_linux_cuda_install_does_not_run_the_build_twice(
        local_backend, config, monkeypatch):
    """The settings window's Install button must be idempotent."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(backend_module, "_cuda_toolkit",
                        lambda: "/opt/cuda/bin/nvcc")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "/usr/bin/cmake")

    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    (cuda / local_backend._exe_name).write_text("")
    local_backend._record_engine("cuda12")
    (Path(config.config_dir) / "models").mkdir(parents=True)
    (Path(config.config_dir) / "models" / "ggml-large-v3-turbo.bin").write_text("")

    calls = []
    monkeypatch.setattr(
        backend_module.subprocess, "run",
        lambda cmd, **kwargs: calls.append(list(cmd))
        or types.SimpleNamespace(returncode=0, stdout="", stderr=""))

    assert local_backend.install("ggml-large-v3-turbo") is True
    assert calls == [], f"the engine was rebuilt: {calls}"


def test_the_linux_cuda_engine_wins_over_the_flat_cpu_one(
        local_backend, config, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True)
    (runtime / local_backend._exe_name).write_text("cpu")
    cuda = runtime / "cuda"
    cuda.mkdir()
    (cuda / local_backend._exe_name).write_text("cuda")
    local_backend._record_engine("cuda12")
    assert local_backend.server_exe == cuda / local_backend._exe_name
    assert local_backend.engine_is_gpu()


def test_a_marker_pointing_at_a_missing_engine_does_not_win(
        local_backend, config, monkeypatch):
    """A marker says cuda12, but the engine was deleted: what runs is CPU."""
    monkeypatch.setattr(sys, "platform", "linux")
    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True)
    (runtime / local_backend._exe_name).write_text("")
    local_backend._record_engine("cuda12")
    assert local_backend.installed_engine() == "cpu"
    assert local_backend.server_exe == runtime / local_backend._exe_name


def test_linux_cuda_start_finds_the_toolkit_libraries(
        local_backend, config, monkeypatch, tmp_path):
    """/opt/cuda is often never in ldconfig; the spawn must say where it is."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    toolkit = tmp_path / "cuda"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "lib64").mkdir()
    monkeypatch.setattr(backend_module, "_cuda_toolkit",
                        lambda: str(toolkit / "bin" / "nvcc"))

    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    (cuda / local_backend._exe_name).write_text("")
    local_backend._record_engine("cuda12")
    model = Path(config.config_dir) / "models"
    model.mkdir(parents=True)
    (model / "ggml-large-v3-turbo.bin").write_text("")

    spawned = {}

    def fake_popen(cmd, **kwargs):
        spawned.update(cmd=cmd, **kwargs)
        return types.SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(backend_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_backend, "_wait_until_ready",
                        lambda *a, **k: True)

    assert local_backend.start("ggml-large-v3-turbo") is not None
    assert spawned["cmd"][0] == str(cuda / local_backend._exe_name)
    assert not any(flag == "-t" for flag in spawned["cmd"])
    lib_path = spawned["env"]["LD_LIBRARY_PATH"]
    # The engine's own directory first: LD_LIBRARY_PATH outranks the
    # binary's absolute build-dir RUNPATH, so this is what keeps the
    # engine working once the build tree is gone. Checked on the raw
    # value: on a Windows runner the simulated Linux paths carry drive
    # letters ("D:/...") that split like list separators.
    assert lib_path.startswith(str(cuda) + ":")
    assert str(toolkit / "lib64") in lib_path


def test_linux_cpu_start_does_not_carry_the_toolkit_env(
        local_backend, config, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    _install_engine(local_backend, config)
    spawned = {}

    def fake_popen(cmd, **kwargs):
        spawned.update(cmd=cmd, **kwargs)
        return types.SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(backend_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_backend, "_wait_until_ready",
                        lambda *a, **k: True)
    assert local_backend.start() is not None
    assert spawned["env"] is None
    assert "-t" in spawned["cmd"]


def test_a_tarball_that_escapes_its_directory_is_refused(tmp_path):
    """Extraction must not be able to write outside the runtime directory."""
    import tarfile as tf

    archive = tmp_path / "evil.tar.gz"
    payload = tmp_path / "payload"
    payload.write_text("owned")
    with tf.open(archive, "w:gz") as tar:
        tar.add(payload, arcname="../../escaped")

    into = tmp_path / "into"
    into.mkdir()
    with pytest.raises(Exception):
        backend_module._extract(archive, into)
    assert not (tmp_path.parent / "escaped").exists()


def test_detect_accelerator_falls_back_to_cpu_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: None)
    assert backend_module.detect_accelerator() == "cpu"


def test_old_drivers_get_the_cuda_11_build(monkeypatch):
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        backend_module.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="470.86\n"),
    )
    assert backend_module.detect_accelerator() == "cuda11"


def test_nvidia_smi_is_spawned_without_a_console_window(monkeypatch):
    """The tray app is windowed; a console child flashes a black prompt.

    CREATE_NO_WINDOW is what stops that. Without it every Windows login
    shows a brief command-line window while the GPU is probed.
    """
    seen = {}

    def fake_run(*args, **kwargs):
        seen.update(kwargs)
        return types.SimpleNamespace(returncode=0, stdout="560.01\n")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(backend_module.subprocess, "run", fake_run)
    assert backend_module.detect_accelerator() == "cuda12"
    expected = getattr(backend_module.subprocess, "CREATE_NO_WINDOW", 0x08000000)
    assert seen.get("creationflags") == expected


# -------------------------------------------------------------- engine choice
def _bundled_cpu_engine(local_backend, config, monkeypatch):
    """A frozen build's payload: the CPU engine and a small model."""
    bundled = Path(config.config_dir) / "bundled"
    (bundled / "engine").mkdir(parents=True)
    (bundled / "engine" / local_backend._exe_name).write_text("cpu engine")
    (bundled / "models").mkdir(parents=True)
    (bundled / "models" / "ggml-base.en-q8_0.bin").write_text("")
    monkeypatch.setattr(backend_module, "bundled_dir", lambda: bundled)
    return bundled


def test_a_gpu_machine_fetches_the_cuda_engine_over_the_bundled_cpu_one(
        local_backend, config, monkeypatch):
    """The bug that made an NVIDIA desktop slower than a laptop.

    install() asked "is there an engine", a frozen build always bundles one,
    and so the cuBLAS engine was never fetched. Downloading large-v3-turbo
    from the settings window then ran a GPU-sized model on the CPU engine:
    sixteen to twenty-five seconds per utterance, every press during which was
    dropped as busy, and the transcript arriving wherever the focus had gone.
    """
    monkeypatch.setattr(sys, "platform", "win32")
    _bundled_cpu_engine(local_backend, config, monkeypatch)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")

    fetched = []

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        fetched.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        """Unpack what the real cuBLAS zip holds: the binary and cuBLAS."""
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)
        (into / "cublas64_12.dll").write_text("")

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    assert local_backend.install("ggml-large-v3-turbo") is True
    assert any("cuda-12.4" in url for url in fetched), (
        f"the GPU engine was never fetched; only {fetched}")
    assert local_backend.installed_engine() == "cuda12"
    assert local_backend.engine_is_gpu()


def test_a_cpu_machine_keeps_the_bundled_engine(
        local_backend, config, monkeypatch):
    """The whole point of bundling one: no download on the common machine."""
    monkeypatch.setattr(sys, "platform", "win32")
    _bundled_cpu_engine(local_backend, config, monkeypatch)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")

    fetched = []
    monkeypatch.setattr(
        backend_module, "_download",
        lambda url, dest, progress=None: fetched.append(url))

    local_backend.install("ggml-base.en-q8_0")
    assert fetched == [], f"downloaded {fetched} with everything already here"


def test_an_engine_installed_before_the_marker_is_read_from_its_libraries(
        local_backend, config, monkeypatch):
    """Upgrades must not have to re-download to know what they already have."""
    monkeypatch.setattr(sys, "platform", "win32")
    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True)
    (runtime / local_backend._exe_name).write_text("")
    assert local_backend.installed_engine() == "cpu"

    (runtime / "cublas64_12.dll").write_text("")
    assert local_backend.installed_engine() == "cuda12"


def test_the_gpu_offer_survives_downloading_a_model(
        local_backend, config, monkeypatch):
    """Fetching a model creates the runtime directory too.

    needs_gpu_upgrade() used to ask whether anything had been downloaded, so
    accepting a model from the settings window silenced the offer - at exactly
    the moment the machine most needed the engine to go with it.
    """
    monkeypatch.setattr(sys, "platform", "win32")
    _bundled_cpu_engine(local_backend, config, monkeypatch)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    assert local_backend.needs_gpu_upgrade() is True

    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    (models / "ggml-large-v3-turbo.bin").write_text("")
    assert local_backend.needs_gpu_upgrade() is True, (
        "a downloaded model was mistaken for a downloaded engine")

    # CUDA engines live in runtime/cuda/ since the directory split (a flat
    # cuBLAS DLL beside the CPU binary poisoned it into 0xC0000005 crashes).
    cuda = Path(config.config_dir) / "runtime" / "cuda"
    cuda.mkdir(parents=True, exist_ok=True)
    (cuda / local_backend._exe_name).write_text("")
    local_backend._record_engine("cuda12")
    assert local_backend.needs_gpu_upgrade() is False


# ------------------------------------------------------- the model chosen
def test_a_saved_model_choice_is_read_from_disk_not_from_the_stale_config(
        local_backend, config):
    """Picking a model in the settings window has to actually change the model.

    The window writes .env and offers a restart; the daemon that comes back
    resolves .env at import, so working_model() reading config.model_name saw
    the value from before. It reported the old model as in use and went on
    running it - the "In Use" label never moved however many times the choice
    was saved and the daemon restarted.
    """
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    for name in ("ggml-large-v3-turbo", "ggml-base.en-q8_0"):
        (models / f"{name}.bin").write_text("")
    assert local_backend.working_model() == "ggml-large-v3-turbo"

    env = Path(config.config_dir) / ".env"
    env.write_text("WHISPER_FLOW_MODEL_NAME=ggml-base.en-q8_0\n",
                   encoding="utf-8")
    assert local_backend.working_model() == "ggml-base.en-q8_0"


def test_a_saved_choice_of_a_bundled_model_is_honoured_too(
        local_backend, config, monkeypatch):
    """The chosen model need not be one that was downloaded."""
    bundled = _bundled_cpu_engine(local_backend, config, monkeypatch)
    assert (bundled / "models" / "ggml-base.en-q8_0.bin").exists()
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    (models / "ggml-large-v3-turbo.bin").write_text("")

    (Path(config.config_dir) / ".env").write_text(
        "WHISPER_FLOW_MODEL_NAME=ggml-base.en-q8_0\n", encoding="utf-8")
    assert local_backend.working_model() == "ggml-base.en-q8_0"


def test_a_saved_choice_that_is_not_on_this_machine_is_ignored(
        local_backend, config):
    """A name with no file behind it must not stop transcription dead."""
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    (models / "ggml-large-v3-turbo.bin").write_text("")
    (Path(config.config_dir) / ".env").write_text(
        "WHISPER_FLOW_MODEL_NAME=ggml-medium.en-q8_0\n", encoding="utf-8")
    assert local_backend.working_model() == "ggml-large-v3-turbo"


# ------------------------------------------------------------- accelerator
def test_the_accelerator_is_detected_once_and_remembered(monkeypatch):
    """nvidia-smi loads a driver before it answers; it is not a cheap call."""
    calls = []

    def counted(_name):
        calls.append(_name)
        return None

    monkeypatch.setattr(backend_module.shutil, "which", counted)
    assert backend_module.detect_accelerator() == "cpu"
    assert backend_module.detect_accelerator() == "cpu"
    assert len(calls) == 1


def test_the_accelerator_can_be_inherited_from_the_environment(monkeypatch):
    """So the windows the daemon launches do not each pay for the probe.

    A cuda answer travels with the driver version the parent read: that pair
    is what makes it trustworthy. See
    test_inherited_cuda_accelerator_is_reprobed_when_no_driver_is_handed_down
    for what happens when only the accelerator arrives.
    """
    monkeypatch.setenv(backend_module.ACCELERATOR_ENV, "cuda12")
    monkeypatch.setenv(backend_module.DRIVER_VERSION_ENV, "580.65")
    monkeypatch.setattr(
        backend_module.shutil, "which",
        lambda _: pytest.fail("probed despite being told the answer"))
    assert backend_module.detect_accelerator() == "cuda12"


def test_a_nonsense_value_in_the_environment_is_probed_past(monkeypatch):
    monkeypatch.setenv(backend_module.ACCELERATOR_ENV, "quantum")
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: None)
    assert backend_module.detect_accelerator() == "cpu"


# ------------------------------------------------------------------- version
def test_the_two_recorded_versions_agree():
    """pyproject names the installer; __version__ had drifted two releases."""
    import tomllib
    from pathlib import Path as P

    import whisper_flow

    root = P(__file__).resolve().parent.parent
    declared = tomllib.load(open(root / "pyproject.toml", "rb"))["project"]["version"]
    assert whisper_flow.__version__ == declared


# ------------------------------------------------------------ model inventory
def test_inventory_marks_installed_current_and_recommended(
        config, local_backend, monkeypatch):
    _install_engine(local_backend, config)   # writes ggml-small.en (the fixture model)
    monkeypatch.setattr(backend_module, "recommended_model",
                        lambda accelerator, **_: "ggml-base.en-q8_0")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")

    rows = {row["name"]: row for row in local_backend.model_inventory()}

    # Parakeet is offered only where our worker is installed; here it is not.
    assert set(rows) == {m for m in MODELS
                         if backend_module.model_kind(m) == "whisper"}
    small = rows["ggml-small.en-q8_0"]
    assert small["installed"] and small["current"] and not small["recommended"]
    base = rows["ggml-base.en-q8_0"]
    assert not base["installed"] and not base["current"] and base["recommended"]


def test_a_model_in_use_that_is_not_in_the_catalogue_still_gets_a_row(
        config, local_backend, monkeypatch):
    """Otherwise the settings window cannot say what it is running.

    MODELS lists the q8_0 builds, but the model in use is whatever is on
    disk - a bundled file, or one put there by hand, under its own name.
    Without a row for it every radio in the window is blank while the app
    transcribes perfectly well, which is the one question that page exists
    to answer.
    """
    config.model_name = "ggml-small.en"          # no q8_0: not in MODELS
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "recommended_model",
                        lambda accelerator, **_: "ggml-base.en-q8_0")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")

    rows = local_backend.model_inventory()

    assert rows[0]["name"] == "ggml-small.en"    # first: it is what is true now
    assert rows[0]["installed"] and rows[0]["current"]
    assert [row["name"] for row in rows].count("ggml-small.en") == 1
    assert sum(row["current"] for row in rows) == 1
    # The catalogue is still offered, so a better model is a click away.
    assert ({m for m in MODELS if backend_module.model_kind(m) == "whisper"}
            <= {row["name"] for row in rows})


# --------------------------------------------------------------- stray servers
def test_cmdline_port_match_recognises_whisper_server_flags():
    # Port flag only; the caller also requires "whisper-server" in argv.
    assert backend_module._cmdline_listens_on_port(
        ["whisper-server", "-m", "m.bin", "--port", "8082"], 8082)
    assert backend_module._cmdline_listens_on_port(
        ["whisper-server", "--port=8082"], 8082)
    assert not backend_module._cmdline_listens_on_port(
        ["whisper-server", "--port", "9"], 8082)


def test_path_match_accepts_deleted_binary_suffix():
    wanted = "/home/x/.config/whisper-flow/runtime/cuda/whisper-server"
    assert backend_module._path_matches_server(wanted, wanted)
    assert backend_module._path_matches_server(wanted + " (deleted)", wanted)
    assert not backend_module._path_matches_server(
        "/home/x/Dev/whisper.cpp/build/bin/whisper-server", wanted)


def test_stop_strays_is_not_a_linux_noop(monkeypatch):
    """Linux used to return 0 immediately; orphans then owned the port."""
    if not sys.platform.startswith("linux"):
        pytest.skip("linux /proc walk")
    # A path nothing is running must still complete the walk and return 0,
    # proving the Linux branch ran rather than the old early-return.
    assert backend_module.stop_strays("/tmp/no-such-whisper-server-for-test") == 0


def test_stop_managed_strays_checks_cpu_and_cuda_paths(tmp_path, monkeypatch):
    seen = []

    def fake_stop(path, keep_pid=None):
        seen.append(str(path))
        return 0

    monkeypatch.setattr(backend_module, "stop_strays", fake_stop)
    backend_module.stop_managed_strays(tmp_path)
    # Both engine locations are always considered, whether the files exist.
    joined = " ".join(seen)
    assert "runtime" in joined
    assert any(p.endswith("whisper-server") or p.endswith("whisper-server.exe")
               for p in seen)
    assert any("cuda" in p for p in seen)


def test_start_clears_managed_and_port_strays_before_spawn(
        local_backend, config, monkeypatch):
    """Regression: orphans made GPU large-v3-turbo ~40x slower on Linux."""
    calls = []

    def note_managed(config_dir, keep_pid=None):
        calls.append(("managed", str(config_dir)))
        return 0

    def note_port(port, keep_pid=None):
        calls.append(("port", port))
        return 0

    class Boom:
        def __init__(self, *a, **k):
            raise OSError("do not really start")

    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "stop_managed_strays", note_managed)
    monkeypatch.setattr(backend_module, "stop_port_whisper_servers", note_port)
    monkeypatch.setattr(backend_module.subprocess, "Popen", Boom)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")

    assert local_backend.start() is None
    assert calls[0] == ("managed", str(config.config_dir))
    assert calls[1] == ("port", config.local_server_port)


# ------------------------------------------------- crash-driven engine refresh
def test_non_native_exits_do_not_count_as_engine_crashes(
        local_backend, config, monkeypatch):
    """Only 0xC0000005 implicates the bytes on disk; exit 1 must not."""
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    assert local_backend.note_crash(1) is False
    assert local_backend._crash_count == 0


def test_three_native_crashes_trigger_a_fresh_engine_download(
        local_backend, config, monkeypatch):
    """The bundled bytes are the prime suspect after repeated 0xC0000005."""
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    calls = []
    monkeypatch.setattr(
        LocalBackend, "_reinstall_cpu_engine",
        lambda self: calls.append(1) or True)
    assert local_backend.note_crash(3221225477) is False
    assert local_backend.note_crash(3221225477) is False
    assert local_backend.note_crash(3221225477) is True
    assert calls == [1]


def test_stale_cuda_accelerator_is_reprobed_when_no_driver_is_handed_down(
        monkeypatch):
    """The answer is inherited across restarts; a removed driver must not stick.

    0.4.349 on Windows: the environment still said cuda12 with no NVIDIA
    driver, so every CPU crash read as a GPU failure and the plain-build
    fallback was never reached.
    """
    monkeypatch.setenv(backend_module.ACCELERATOR_ENV, "cuda12")
    monkeypatch.delenv(backend_module.DRIVER_VERSION_ENV, raising=False)
    monkeypatch.setattr(backend_module, "_accelerator", None)
    monkeypatch.setattr(backend_module, "_probe_accelerator", lambda: "cpu")

    assert backend_module.detect_accelerator() == "cpu"


def test_inherited_cuda_accelerator_is_kept_when_a_driver_was_proven(
        monkeypatch):
    """The parent hands down the version it read: no second nvidia-smi call."""
    monkeypatch.setenv(backend_module.ACCELERATOR_ENV, "cuda12")
    monkeypatch.setenv(backend_module.DRIVER_VERSION_ENV, "580.65")
    monkeypatch.setattr(backend_module, "_accelerator", None)

    def boom():
        raise AssertionError("must not re-probe when a driver is proven")

    monkeypatch.setattr(backend_module, "_probe_accelerator", boom)
    assert backend_module.detect_accelerator() == "cuda12"


def test_cpu_fallback_never_quarantines_the_cpu_engine(
        local_backend, config, monkeypatch):
    """A CPU crash is not a GPU failure; the file has to survive to be counted.

    Quarantining the runtime binary on the fallback path renamed it after
    every failed start, which reset the crash counter and left the no-BLAS
    escalation unreachable.
    """
    _install_engine(local_backend, config)
    exe = Path(config.config_dir) / "runtime" / local_backend._exe_name
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(LocalBackend, "start", lambda self, *a, **k: None)
    monkeypatch.setattr(LocalBackend, "ensure_cpu_engine",
                        lambda self, allow_download=True: True)

    assert local_backend._start_with_fallback_locked(
        None, allow_download=False) is None
    assert exe.exists(), "the CPU engine was moved aside by a non-GPU failure"
    assert not (exe.parent / (exe.name + ".failed")).exists()


def test_cpu_crashes_reach_the_plain_engine_through_the_gpu_fallback(
        local_backend, config, monkeypatch):
    """The whole 0.4.349 loop, with the quarantine gone.

    Three crashes reinstall the BLAS bytes; three more on those fresh bytes
    must escalate to the no-BLAS build instead of quarantining and looping.
    """
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(LocalBackend, "start", lambda self, *a, **k: None)
    monkeypatch.setattr(LocalBackend, "ensure_cpu_engine",
                        lambda self, allow_download=True: True)
    reinstalls, plain = [], []
    monkeypatch.setattr(LocalBackend, "_reinstall_cpu_engine",
                        lambda self: reinstalls.append(1) or True)
    monkeypatch.setattr(LocalBackend, "_download_plain_engine",
                        lambda self: plain.append(1) or True)

    def failing_hotkey():
        local_backend._start_with_fallback_locked(None, allow_download=False)
        local_backend.note_crash(0xC0000005)

    for _ in range(3):
        failing_hotkey()
    assert reinstalls == [1]

    for _ in range(3):
        failing_hotkey()
    assert plain == [1]
    assert local_backend._plain_fallback_done is True


def test_a_crash_fallback_never_rewrites_the_saved_model_choice(
        local_backend, config, monkeypatch):
    """0.4.354: selecting medium "did not work" because one crash saved base.

    The fallback to base is a decision for this session. Persisting it over
    WHISPER_FLOW_MODEL_NAME - the key the Settings radio is read from - moved
    the radio to base, so the user's own choice looked like it had been
    refused. It must survive; the next process tries it again.
    """
    env = Path(config.config_dir) / ".env"
    env.write_text("WHISPER_FLOW_MODEL_NAME=ggml-medium.en-q8_0\n",
                   encoding="utf-8")
    config.model_name = "ggml-medium.en-q8_0"
    for name in ("ggml-medium.en-q8_0", "ggml-base.en-q8_0"):
        model = Path(config.config_dir) / "models" / f"{name}.bin"
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_text("")
    # The fallback path only opens when the machine looks GPU-capable, which
    # is the machine that reported this.
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(LocalBackend, "start", lambda self, *a, **k: None)
    monkeypatch.setattr(LocalBackend, "ensure_cpu_engine",
                        lambda self, allow_download=True: True)

    assert local_backend._start_with_fallback_locked(
        None, allow_download=False) is None

    assert "ggml-medium.en-q8_0" in env.read_text(encoding="utf-8")
    # This session falls back to base for the server...
    assert local_backend._last_started_model == "ggml-base.en-q8_0"
    assert local_backend.working_model() == "ggml-base.en-q8_0"
    # ...but a CLI decode still loads the model the user saved. The
    # server fallback is what turned an installed large model into base.en.
    assert local_backend.decode_model() == "ggml-medium.en-q8_0"
    assert local_backend.config.model_name == "ggml-medium.en-q8_0"
    # ...and a fresh process asks for the user's model again.
    fresh = LocalBackend(FakeConfig(config.config_dir))
    assert fresh.working_model() == "ggml-medium.en-q8_0"


def test_a_gpu_server_crash_leaves_the_cuda_engine_in_place(
        local_backend, config, monkeypatch):
    """0.4.361: the first server death quarantined the engine just installed.

    Every server on that PC dies with 0xC0000005. whisper-cli in the CUDA
    directory still decodes. Deleting the server binary made the install
    look like it had never happened.
    """
    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    exe = cuda / local_backend._exe_name
    exe.write_text("cuda")
    local_backend._record_engine("cuda12")
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    for name in ("ggml-large-v3-turbo", "ggml-base.en-q8_0"):
        (models / f"{name}.bin").write_text("")
    env = Path(config.config_dir) / ".env"
    env.write_text("WHISPER_FLOW_MODEL_NAME=ggml-large-v3-turbo\n",
                   encoding="utf-8")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")
    monkeypatch.setattr(LocalBackend, "start", lambda self, *a, **k: None)
    monkeypatch.setattr(LocalBackend, "ensure_cpu_engine",
                        lambda self, allow_download=True: True)

    assert local_backend._start_with_fallback_locked(
        "ggml-large-v3-turbo", allow_download=False) is None

    assert exe.exists()
    assert not exe.with_suffix(exe.suffix + ".failed").exists()
    assert local_backend.installed_engine() == "cuda12"
    assert local_backend.working_model() == "ggml-base.en-q8_0"
    assert local_backend.decode_model() == "ggml-large-v3-turbo"


def test_a_cpu_fallback_download_does_not_hide_the_cuda_engine(
        local_backend, config):
    runtime = Path(config.config_dir) / "runtime"
    (runtime / "cuda").mkdir(parents=True)
    (runtime / "cuda" / local_backend._exe_name).write_text("cuda")
    local_backend._record_engine("cuda12")
    (runtime / local_backend._exe_name).write_text("cpu")

    local_backend._record_cpu_fallback("cpu")

    assert local_backend.installed_engine() == "cuda12"
    assert "cuda12" in (runtime / "engine.kind").read_text(encoding="utf-8")


def test_adopting_the_gpu_engine_forgets_a_plain_cli(local_backend, config):
    """The doctor records whichever cli decoded. That memory must not stay
    ahead of CUDA after the GPU engine is installed, or dictation never
    leaves the CPU binary.
    """
    name = "whisper-cli.exe" if sys.platform == "win32" else "whisper-cli"
    runtime = Path(config.config_dir) / "runtime"
    for folder in ("cuda", "plain", ""):
        directory = runtime / folder if folder else runtime
        directory.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text("cli")
    (runtime / "cuda" / local_backend._exe_name).write_text("cuda")
    local_backend._record_engine("cuda12")
    (runtime / "cli-working.txt").write_text("plain", encoding="utf-8")
    assert local_backend.cli_paths()[0].parent.name == "plain"

    local_backend._clear_stale_cli_preference()

    assert local_backend.cli_paths()[0].parent.name == "cuda"


def test_adopting_the_gpu_model_replaces_only_the_bundled_default(
        local_backend, config):
    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    (cuda / local_backend._exe_name).write_text("cuda")
    local_backend._record_engine("cuda12")
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    (models / "ggml-base.en-q8_0.bin").write_text("")
    env = Path(config.config_dir) / ".env"
    env.write_text("WHISPER_FLOW_MODEL_NAME=ggml-base.en-q8_0\n",
                   encoding="utf-8")

    assert local_backend.adopt_gpu_model() == "ggml-large-v3-turbo"
    assert envfile_model(env) == "ggml-large-v3-turbo"
    assert not (runtime / "gpu-model-adopted").exists()

    (models / "ggml-large-v3-turbo.bin").write_text("")
    assert local_backend.adopt_gpu_model() == "ggml-large-v3-turbo"
    assert (runtime / "gpu-model-adopted").read_text(encoding="utf-8").strip() == "adopted"
    local_backend._last_started_model = "ggml-base.en-q8_0"
    assert local_backend.working_model() == "ggml-base.en-q8_0"
    assert local_backend.decode_model() == "ggml-large-v3-turbo"


def test_an_explicit_model_choice_survives_gpu_adoption(local_backend, config):
    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    (cuda / local_backend._exe_name).write_text("cuda")
    local_backend._record_engine("cuda12")
    models = Path(config.config_dir) / "models"
    models.mkdir(parents=True)
    (models / "ggml-medium.en-q8_0.bin").write_text("")
    env = Path(config.config_dir) / ".env"
    env.write_text("WHISPER_FLOW_MODEL_NAME=ggml-medium.en-q8_0\n",
                   encoding="utf-8")

    assert local_backend.adopt_gpu_model() is None
    assert envfile_model(env) == "ggml-medium.en-q8_0"
    assert "kept" in (runtime / "gpu-model-adopted").read_text(encoding="utf-8")


def envfile_model(env: Path) -> str:
    for line in env.read_text(encoding="utf-8").splitlines():
        if line.startswith("WHISPER_FLOW_MODEL_NAME="):
            return line.split("=", 1)[1]
    return ""


def test_crash_counter_resets_for_a_different_engine_file(
        local_backend, config, monkeypatch):
    """A fresh download gets a clean slate; only the same bytes accumulate."""
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    monkeypatch.setattr(
        LocalBackend, "_reinstall_cpu_engine", lambda self: True)
    local_backend.note_crash(3221225477)
    local_backend.note_crash(3221225477)
    # Engine file replaced (new size): counter restarts from 1, no reinstall.
    exe = Path(config.config_dir) / "runtime" / local_backend._exe_name
    exe.write_text("a different, longer engine binary")
    assert local_backend.note_crash(3221225477) is False
    assert local_backend._crash_count == 1


# ------------------------------------------- engine directory separation
def test_cuda_and_cpu_engines_unpack_into_separate_directories(
        local_backend, config, monkeypatch):
    """cuBLAS DLLs beside the CPU binary poisoned it into 0xC0000005 crashes."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        # Real archives keep the binary and its DLLs side by side, one
        # directory deep.
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)
        (into / "cublas64_12.dll").write_text("")

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    assert local_backend.install("ggml-base.en-q8_0") is True
    cuda = Path(config.config_dir) / "runtime" / "cuda"
    assert (cuda / local_backend._exe_name).exists()
    assert (cuda / "cublas64_12.dll").exists()
    # Nothing from the CUDA set may land beside the CPU binary.
    flat = Path(config.config_dir) / "runtime"
    assert not (flat / "cublas64_12.dll").exists()
    assert local_backend.installed_engine() == "cuda12"


def test_cpu_unpack_evicts_stale_cuda_dlls(
        local_backend, config, monkeypatch):
    """Legacy shared-layout dirs hold the DLLs that crashed every model."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "cublas64_12.dll").write_text("stale")
    (runtime / "cudart64_12.dll").write_text("stale")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    assert local_backend.install("ggml-base.en-q8_0") is True
    assert not (runtime / "cublas64_12.dll").exists()
    assert not (runtime / "cudart64_12.dll").exists()
    assert (runtime / local_backend._exe_name).exists()


def test_second_install_over_an_existing_engine_does_not_fail(
        local_backend, config, monkeypatch):
    """Re-installing (e.g. retrying the GPU download) must overwrite."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "bench.exe").write_text("old")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / "bench.exe").write_text("new")
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    assert local_backend.install("ggml-base.en-q8_0") is True
    assert (runtime / "bench.exe").read_text() == "new"


def test_reinstall_forces_a_fresh_download_even_when_bundled_exists(
        local_backend, config, monkeypatch):
    """The bundled copy can be the crashing one; 'present' is not 'healthy'."""
    monkeypatch.setattr(sys, "platform", "win32")
    _bundled_cpu_engine(local_backend, config, monkeypatch)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("x" * 100)

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    # ensure() is satisfied by bundled and downloads nothing...
    assert local_backend.ensure_cpu_engine() is True
    runtime = Path(config.config_dir) / "runtime"
    assert not (runtime / local_backend._exe_name).exists()
    # ...but reinstall (post-crash) fetches pristine bytes that win.
    assert local_backend._reinstall_cpu_engine() is True
    assert (runtime / local_backend._exe_name).read_bytes() == b"x" * 200_000
    assert local_backend.server_exe == runtime / local_backend._exe_name


def test_drivers_between_527_and_549_get_the_cuda_11_build(monkeypatch):
    """The 12.4 cuBLAS runtime needs R550+; R527-R549 dies on it instantly."""
    monkeypatch.setattr(backend_module.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        backend_module.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="537.58\n"),
    )
    backend_module._accelerator = None
    backend_module._driver_version = ""
    try:
        assert backend_module.detect_accelerator() == "cuda11"
        assert backend_module._driver_version == "537.58"
    finally:
        backend_module._accelerator = None
        backend_module._driver_version = ""


def test_quarantine_moves_only_the_failed_binary(
        local_backend, config, monkeypatch):
    """A GPU crash must not wipe the good CPU engine (or vice versa)."""
    monkeypatch.setattr(sys, "platform", "win32")
    runtime = Path(config.config_dir) / "runtime"
    cuda = runtime / "cuda"
    cuda.mkdir(parents=True)
    (runtime / local_backend._exe_name).write_text("cpu engine")
    (cuda / local_backend._exe_name).write_text("cuda engine")
    local_backend._record_engine("cuda12")

    local_backend._quarantine_faulty_engine(cuda / local_backend._exe_name)
    assert not (cuda / local_backend._exe_name).exists()
    assert (cuda / (local_backend._exe_name + ".failed")).exists()
    # The innocent CPU binary is untouched.
    assert (runtime / local_backend._exe_name).exists()


def test_persistent_crashes_escalate_to_the_plain_engine(
        local_backend, config, monkeypatch):
    """A fresh BLAS binary that still faults implicates BLAS, not the bytes."""
    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    monkeypatch.setattr(
        LocalBackend, "_reinstall_cpu_engine", lambda self: True)
    monkeypatch.setattr(
        LocalBackend, "_download_plain_engine", lambda self: True)
    assert local_backend.note_crash(3221225477) is False
    assert local_backend.note_crash(3221225477) is False
    assert local_backend.note_crash(3221225477) is True  # fresh BLAS reinstall
    # Next crash round: the reinstall already happened, so escalate.
    local_backend._last_reinstall_identity = local_backend._engine_identity(
        local_backend.server_exe)
    local_backend._crash_count = 0
    local_backend._crash_engine = None
    for _ in range(2):
        assert local_backend.note_crash(3221225477) is False
    assert local_backend.note_crash(3221225477) is True
    assert local_backend._plain_fallback_done is True


def test_plain_engine_download_goes_to_its_own_directory(
        local_backend, config, monkeypatch):
    """The plain set must not land beside the BLAS binary either."""
    monkeypatch.setattr(sys, "platform", "win32")

    def fake_download(url, dest, progress=None, cancel_event=None, **_kw):
        assert "whisper-bin-x64.zip" in url
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("")

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / local_backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    assert local_backend._download_plain_engine() is True
    plain = Path(config.config_dir) / "runtime" / "plain"
    assert (plain / local_backend._exe_name).exists()
    assert local_backend.installed_engine() == "cpu-plain"
    assert local_backend.server_exe == plain / local_backend._exe_name
    assert "compatibility" in local_backend.engine_summary()


def test_where_speech_runs_is_said_in_words_anyone_knows(local_backend,
                                                         monkeypatch):
    """"Vulkan GPU" meant nothing to the people reading it; "your GPU" does.

    The build's own name stays in engine_summary(), for the log and for
    whoever helps them.
    """
    for engine, plain in (("vulkan", "your GPU"), ("cuda12", "your GPU"),
                          ("cpu-resident", "your CPU"),
                          ("cpu-plain", "your CPU"), ("cpu", "your CPU")):
        monkeypatch.setattr(local_backend, "installed_engine",
                            lambda e=engine: e)
        assert local_backend.engine_plain() == plain, engine
        assert local_backend.engine_on_gpu() == (plain == "your GPU")
    assert "Vulkan" not in local_backend.gpu_upgrade_note()


def test_hotkey_path_never_downloads(local_backend, config, monkeypatch):
    """A missing engine/model on Super+Alt must fail fast, not fetch GBs."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cuda12")

    def boom(*a, **k):
        raise AssertionError("no network on the hotkey path")

    monkeypatch.setattr(backend_module, "_download", boom)
    # Nothing installed: no exe, no model.
    assert local_backend.start("ggml-base.en-q8_0", allow_download=False) is None
    assert local_backend.start_with_fallback(
        "ggml-base.en-q8_0", allow_download=False) is None


def test_readiness_probe_speaks_http_not_raw_tcp(
        local_backend, config, monkeypatch):
    """A bare open-close is an abnormal edge for an HTTP server; the probe
    must complete a request/response round-trip instead."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(404)
            self.end_headers()
            try:
                self.wfile.write(b"{}")
            except BrokenPipeError:
                pass

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    config.local_server_port = port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        local_backend._process = None   # never "exited": only probe matters
        assert local_backend._wait_until_ready(timeout=5.0) is True
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_readiness_gives_up_when_nothing_listens(
        local_backend, config, monkeypatch):
    """No listener: False after the timeout, without hanging the caller."""
    import socket

    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    finally:
        sock.close()
    config.local_server_port = port
    local_backend._process = None
    assert local_backend._wait_until_ready(timeout=1.0) is False


def test_concurrent_installs_share_one_download(tmp_path, monkeypatch):
    """Two threads installing at once must not write the same files twice."""
    import threading

    from whisper_flow import backend as backend_module
    from whisper_flow.backend import LocalBackend

    class Cfg:
        config_dir = tmp_path
        model_name = "ggml-base.en-q8_0"
        local_server_port = 18080

    backend = LocalBackend(Cfg())
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    started = threading.Event()
    release = threading.Event()
    calls = []

    def fake_download(url, dest, progress=None, cancel_event=None,
                      keepalive=None, **_kw):
        calls.append(url)
        started.set()
        assert release.wait(timeout=10)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("x" * 100)

    def fake_extract(archive, into):
        into.mkdir(parents=True, exist_ok=True)
        (into / backend._exe_name).write_bytes(b"x" * 200_000)

    monkeypatch.setattr(backend_module, "_download", fake_download)
    monkeypatch.setattr(backend_module, "_extract", fake_extract)

    # Pre-place the model so only the engine download is exercised.
    models = tmp_path / "models"
    models.mkdir(parents=True)
    (models / "ggml-base.en-q8_0.bin").write_text("x" * 100)

    results = []
    first = threading.Thread(
        target=lambda: results.append(("first", backend.install("ggml-base.en-q8_0"))))
    second = threading.Thread(
        target=lambda: results.append(("second", backend.install("ggml-base.en-q8_0"))))
    first.start()
    assert started.wait(timeout=10)
    second.start()
    # Let the second thread arrive at the lock while the first downloads.
    import time
    time.sleep(1.0)
    release.set()
    first.join(timeout=10)
    second.join(timeout=10)
    # Second install waited on the lock, then saw the finished engine and
    # no-op'd instead of downloading again.
    assert sorted(results) == [("first", True), ("second", True)]
    engine_downloads = [u for u in calls if "whisper-blas" in u]
    assert len(engine_downloads) == 1


def test_lock_waiter_gives_up_instead_of_corrupting(tmp_path):
    """Past the timeout the waiter fails honestly; it never writes blind."""
    from whisper_flow import backend as backend_module

    lock = tmp_path / "install.lock"
    lock.write_text("99999")  # holder that will never release or touch
    import time
    old = time.monotonic()
    try:
        with pytest.raises(backend_module.InstallBusyError):
            backend_module._acquire_install_lock(
                tmp_path, timeout=0.1)
    finally:
        # No waiting around: deadline math must hold even on coarse clocks.
        assert time.monotonic() - old < 30


# ------------------------------------------------- install-lock sanity
def _lock_in(config_dir, age_seconds):
    """An install.lock with a given mtime age."""
    import os
    import time
    from pathlib import Path

    from whisper_flow.backend import _install_lock_path

    path = _install_lock_path(Path(config_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("1234")
    old = time.time() - age_seconds
    os.utime(path, (old, old))
    return path


def test_stale_lock_is_stolen_immediately(tmp_path):
    """A dead download's lock must not block the next install for 30min.

    The steal check compared monotonic() (uptime) against st_mtime
    (epoch), so every age read as minus fifty years and stale locks
    were never stolen: one crashed download broke installs forever.
    """
    import time

    from whisper_flow.backend import _acquire_install_lock

    _lock_in(tmp_path, age_seconds=200)
    started = time.monotonic()
    held = _acquire_install_lock(tmp_path, timeout=5)
    assert time.monotonic() - started < 5
    assert held is not None
    from whisper_flow.backend import _release_install_lock

    _release_install_lock(held)


def test_fresh_lock_blocks_but_eventually_gives_up(tmp_path):
    from whisper_flow.backend import InstallBusyError, _acquire_install_lock

    _lock_in(tmp_path, age_seconds=5)
    try:
        _acquire_install_lock(tmp_path, timeout=1)
    except InstallBusyError:
        return
    raise AssertionError("a live lock should raise InstallBusyError")


def test_install_in_progress_tracks_lock_freshness(tmp_path):
    from whisper_flow.backend import install_in_progress

    assert install_in_progress(tmp_path) is False
    _lock_in(tmp_path, age_seconds=5)
    assert install_in_progress(tmp_path) is True
    _lock_in(tmp_path, age_seconds=500)
    assert install_in_progress(tmp_path) is False


def test_engine_binary_ok_needs_a_real_binary(tmp_path):
    from whisper_flow.backend import _engine_binary_ok

    assert _engine_binary_ok(tmp_path, "whisper-server") is False
    small = tmp_path / "whisper-server"
    small.write_bytes(b"x" * 1000)
    assert _engine_binary_ok(tmp_path, "whisper-server") is False
    small.write_bytes(b"x" * 200_000)
    assert _engine_binary_ok(tmp_path, "whisper-server") is True


# ------------------------------------------------- shared machine store
@pytest.fixture
def shared_store(tmp_path, monkeypatch):
    """A fake %PROGRAMDATA%/whisper-flow, via the documented override."""
    store = tmp_path / "ProgramData" / "whisper-flow"
    monkeypatch.setenv("WHISPER_FLOW_SHARED_DIR", str(store))
    return store


def _seed_shared(store, backend, model="ggml-small.en-q8_0", cuda=False):
    exe_dir = store / "runtime" / ("cuda" if cuda else "")
    exe_dir.mkdir(parents=True, exist_ok=True)
    (exe_dir / backend._exe_name).write_text("shared engine")
    models = store / "models"
    models.mkdir(parents=True, exist_ok=True)
    (models / f"{model}.bin").write_text("shared model")
    return store


def test_shared_store_serves_a_locked_down_machine(
        local_backend, config, shared_store):
    """No user downloads, no bundle: engine + model from the shared store."""
    _seed_shared(shared_store, local_backend)
    assert local_backend.server_exe == (
        shared_store / "runtime" / local_backend._exe_name)
    assert local_backend.model_path() == (
        shared_store / "models" / f"{config.model_name}.bin")
    assert local_backend.is_installed() is True
    assert "shared store" in local_backend.describe()


def test_shared_wins_over_user_downloads(local_backend, config, shared_store):
    """Admin-written provenance outranks an AppData download.

    On a machine whose endpoint protection kills user-profile binaries,
    the same bytes from the shared store are the experiment worth
    trying - and it happens automatically once anything is seeded there.
    Which copy won is in describe(), so shadowing stays visible.
    """
    _seed_shared(shared_store, local_backend)
    exe = Path(config.config_dir) / "runtime" / local_backend._exe_name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("user engine")
    assert local_backend.server_exe == (
        shared_store / "runtime" / local_backend._exe_name)
    assert "shared store" in local_backend.describe()


def test_shared_cuda_reads_as_cuda(local_backend, config, shared_store):
    _seed_shared(shared_store, local_backend, cuda=True)
    assert local_backend.installed_engine() == "cuda12"
    assert local_backend.server_exe == (
        shared_store / "runtime" / "cuda" / local_backend._exe_name)


def test_quarantine_leaves_the_shared_store_alone(
        local_backend, config, shared_store):
    """Renaming a machine-wide binary would break every user (and fail
    without admin rights anyway): report, do not touch."""
    # The shared store lives outside any home directory in production
    # (%PROGRAMDATA% vs %USERPROFILE%); reproduce that layout here.
    local_backend.config.config_dir = shared_store.parent / "home"
    _seed_shared(shared_store, local_backend)
    exe = shared_store / "runtime" / local_backend._exe_name
    local_backend._quarantine_faulty_engine(exe)
    assert exe.exists()
    assert not list(shared_store.rglob("*.failed"))


def test_working_model_sees_shared_models(local_backend, config, shared_store):
    _seed_shared(shared_store, local_backend, model="ggml-base.en-q8_0")
    local_backend.config.model_name = "ggml-base.en-q8_0"
    assert local_backend.working_model() == "ggml-base.en-q8_0"


def test_absent_shared_store_changes_nothing(local_backend, config,
                                             shared_store):
    assert local_backend.server_exe == (
        Path(config.config_dir) / "runtime" / local_backend._exe_name)
    assert local_backend.is_installed() is False


# ------------------------------------------------- externally removed engine
def test_removed_engine_is_named_not_replaced_silently(
        local_backend, config):
    """Marker + missing binary = something outside the app removed it."""
    from pathlib import Path

    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    local_backend._record_engine("cpu")
    assert local_backend.engine_removed_externally() == "cpu"


def test_present_engine_is_not_flagged(local_backend, config):
    from pathlib import Path

    runtime = Path(config.config_dir) / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    (runtime / local_backend._exe_name).write_text("engine")
    local_backend._record_engine("cpu")
    assert local_backend.engine_removed_externally() is None


def test_no_marker_means_no_accusation(local_backend, config):
    assert local_backend.engine_removed_externally() is None


def test_mark_of_the_web_is_none_off_windows(monkeypatch):
    import sys

    from whisper_flow.backend import LocalBackend

    monkeypatch.setattr(sys, "platform", "linux")
    assert LocalBackend.has_mark_of_the_web("/tmp/x") is None


# ------------------------------------------------- port fallback
def test_pick_port_prefers_the_configured_one(local_backend):
    assert local_backend._pick_port() == 18080


def test_pick_port_steps_over_a_held_port(local_backend, monkeypatch):
    import socket

    held = {18080}

    class FakeSocket:
        def __init__(self, *a, **k):
            pass

        def bind(self, addr):
            if addr[1] in held:
                raise OSError("held")

        def close(self):
            pass

    monkeypatch.setattr(socket, "socket", FakeSocket)
    assert local_backend._pick_port() == 18081


def test_pick_port_gives_up_gracefully(local_backend, monkeypatch):
    import socket

    class BusySocket:
        def __init__(self, *a, **k):
            pass

        def bind(self, addr):
            raise OSError("held")

        def close(self):
            pass

    monkeypatch.setattr(socket, "socket", BusySocket)
    assert local_backend._pick_port() == 18080


def test_url_follows_the_active_port(local_backend):
    assert "18080" in local_backend.url
    local_backend._active_port = 18083
    assert "18083" in local_backend.url


# ------------------------------------------------- plain-engine-once guard
def test_plain_engine_is_not_fetched_twice_in_one_session(
        local_backend, config, monkeypatch):
    """Bundled crash → plain download → plain crash → terminal, not loop."""
    from unittest.mock import Mock

    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, "detect_accelerator", lambda: "cpu")
    local_backend._plain_fallback_done = True
    local_backend._plain_engine_failed = True
    notified = []
    local_backend._notify = notified.append
    fetch = Mock(return_value=True)
    monkeypatch.setattr(local_backend, "_download_plain_engine", fetch)
    for _ in range(3):
        local_backend.note_crash(0xC0000005)
    fetch.assert_not_called()
    assert any("can't run on this pc" in note.lower() for note in notified)


# ------------------------------------------------- CLI fallback
def _cli_backend(local_backend, config, tmp_path):
    """A backend whose engine dir holds a whisper-cli 'binary'."""
    from pathlib import Path

    exe = Path(config.config_dir) / "runtime" / local_backend._exe_name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("engine")
    cli = exe.parent / ("whisper-cli.exe"
                        if sys.platform == "win32" else "whisper-cli")
    cli.write_text("cli")
    model = Path(config.config_dir) / "models" / "ggml-base.en-q8_0.bin"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("model")
    local_backend.config.model_name = "ggml-base.en-q8_0"
    return cli


def test_cli_fallback_needs_a_cli_binary(local_backend, config):
    _install_engine(local_backend, config)
    assert local_backend.cli_path() is None
    assert local_backend.transcribe_file_cli("/tmp/x.wav") is None


def test_cli_fallback_refuses_unknown_flags(local_backend, config,
                                            monkeypatch):
    import subprocess

    _cli_backend(local_backend, config, None)

    def fake_run(cmd, **k):
        assert "--help" in cmd
        return types.SimpleNamespace(returncode=0, stdout="usage: stuff",
                                     stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli("/tmp/x.wav") is None


def test_cli_mode_marker_round_trip_and_server_short_circuit(
        local_backend, config, monkeypatch):
    """CLI mode is on disk (survives restarts) and no server is ever spawned."""
    assert local_backend.cli_mode() is False
    local_backend.set_cli_mode(True)
    assert local_backend.cli_mode() is True

    monkeypatch.setattr(local_backend, "_process", None)
    assert local_backend.start() is None
    assert local_backend._start_with_fallback_locked(
        None, allow_download=False) is None

    local_backend.set_cli_mode(False)
    assert local_backend.cli_mode() is False


def test_cli_fallback_tries_the_next_engine_when_the_first_fails(
        local_backend, config, monkeypatch, tmp_path):
    """The CUDA CLI can be broken while the plain one works; try both."""
    import subprocess

    cuda = Path(config.config_dir) / "runtime" / "cuda" / "whisper-cli.exe"
    plain = Path(config.config_dir) / "runtime" / "plain" / "whisper-cli.exe"
    for cli in (cuda, plain):
        cli.parent.mkdir(parents=True, exist_ok=True)
        cli.write_text("cli")
    model = Path(config.config_dir) / "models" / "ggml-base.en-q8_0.bin"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("model")
    local_backend.config.model_name = "ggml-base.en-q8_0"
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)

    monkeypatch.setattr(local_backend, "cli_paths", lambda: [cuda, plain])
    monkeypatch.setattr(local_backend, "_cli_supports_output_file",
                        lambda cli: True)

    def fake_run(cmd, **k):
        if "cuda" in str(cmd[0]):
            return types.SimpleNamespace(returncode=1, stdout="", stderr="bad")
        for i, part in enumerate(cmd):
            if part == "--output-file":
                Path(cmd[i + 1] + ".txt").write_text("from plain\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli(str(wav)) == "from plain"


def test_cli_fallback_returns_file_text(local_backend, config, monkeypatch,
                                        tmp_path):
    import subprocess

    _cli_backend(local_backend, config, tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)

    def fake_run(cmd, **k):
        if "--help" in cmd:
            return types.SimpleNamespace(
                returncode=0,
                stdout="--output-txt --output-file -m -f", stderr="")
        for i, part in enumerate(cmd):
            if part == "--output-file":
                Path(cmd[i + 1] + ".txt").write_text("hello cli\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli(str(wav)) == "hello cli"


def test_cli_probe_timeout_tries_transcription_anyway(
        local_backend, config, monkeypatch, tmp_path):
    """A --help that times out (EDR scan, cold DLL map) is not a verdict.

    The 0.4.358 report: the CUDA whisper-cli probe timed out after 15s and
    the timeout was cached as "unsupported", so CLI transcription silently
    did nothing for the rest of the process.
    """
    import subprocess

    cli = _cli_backend(local_backend, config, tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)
    probes = []

    def fake_run(cmd, **k):
        if "--help" in cmd:
            probes.append(cmd)
            # Beside the binary, so its DLL set resolves without a search.
            assert k.get("cwd") == str(Path(cmd[0]).parent)
            raise subprocess.TimeoutExpired(cmd, 30)
        for i, part in enumerate(cmd):
            if part == "--output-file":
                Path(cmd[i + 1] + ".txt").write_text("hello cli\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli(str(wav)) == "hello cli"
    assert str(cli) not in getattr(local_backend, "_cli_flag_cache", {})


def test_cli_probe_crash_tries_transcription_anyway(
        local_backend, config, monkeypatch, tmp_path):
    """A nonzero --help exit proves nothing about the flags either."""
    import subprocess

    _cli_backend(local_backend, config, tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)

    def fake_run(cmd, **k):
        if "--help" in cmd:
            return types.SimpleNamespace(returncode=1, stdout="", stderr="bad")
        for i, part in enumerate(cmd):
            if part == "--output-file":
                Path(cmd[i + 1] + ".txt").write_text("hello cli\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli(str(wav)) == "hello cli"


def test_cli_stdout_fallback_when_no_text_file(
        local_backend, config, monkeypatch, tmp_path):
    """Flags present but no .txt written: read stdout minus timestamps."""
    import subprocess

    _cli_backend(local_backend, config, tmp_path)
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)

    def fake_run(cmd, **k):
        if "--help" in cmd:
            return types.SimpleNamespace(
                returncode=0,
                stdout="--output-txt --output-file -m -f", stderr="")
        return types.SimpleNamespace(
            returncode=0,
            stdout="[00:00:00.000 --> 00:00:02.000]  hello cli\n",
            stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend.transcribe_file_cli(str(wav)) == "hello cli"


def test_cli_mode_stale_marker_reprobes_server(local_backend, config):
    """CLI mode diagnosed for one model must not block another.

    The 0.4.358 report: the doctor settled on CLI mode while base was
    selected, and large-v3-turbo was then never even attempted - start()
    short-circuited on the stale marker.
    """
    _install_engine(local_backend, config)
    local_backend.set_cli_mode(True)
    assert local_backend.cli_mode() is True
    big = Path(config.config_dir) / "models" / "ggml-large-v3-turbo.bin"
    big.write_text("model")
    local_backend.config.model_name = "ggml-large-v3-turbo"
    assert local_backend._reconsider_cli_mode("ggml-large-v3-turbo") is False
    assert local_backend.cli_mode() is False


def test_cli_mode_fresh_marker_short_circuits(local_backend, config):
    """Same model and engine as diagnosed: no server is spawned."""
    _install_engine(local_backend, config)
    local_backend.set_cli_mode(True)
    assert local_backend._reconsider_cli_mode(None) is True
    assert local_backend.cli_mode() is True


def test_legacy_cli_marker_reprobes_once(local_backend, config):
    """Markers from before model/engine tracking carry no context."""
    _install_engine(local_backend, config)
    marker = Path(config.config_dir) / "runtime" / "cli-mode"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("1", encoding="utf-8")
    assert local_backend._reconsider_cli_mode(None) is False
    assert local_backend.cli_mode() is False


def test_cli_probe_reads_help_from_stderr(local_backend, config, monkeypatch,
                                          tmp_path):
    """whisper.cpp prints usage to stderr on several vintages.

    The 0.4.360 report: a working plain CLI was skipped twice because
    stdout was empty - stdout alone misreads those builds as flagless.
    """
    import subprocess

    _cli_backend(local_backend, config, tmp_path)

    def fake_run(cmd, **k):
        assert "--help" in cmd
        return types.SimpleNamespace(
            returncode=0, stdout="",
            stderr="--output-txt --output-file -m -f")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert local_backend._cli_supports_output_file(
        local_backend.cli_path()) is True


def test_cli_probe_rejection_names_the_dir(local_backend, config, monkeypatch,
                                           tmp_path):
    _cli_backend(local_backend, config, tmp_path)
    import subprocess

    from whisper_flow.logging import clear_log, recent_log

    def fake_run(cmd, **k):
        return types.SimpleNamespace(returncode=0, stdout="usage",
                                      stderr="usage")

    monkeypatch.setattr(subprocess, "run", fake_run)
    clear_log()
    assert local_backend._cli_supports_output_file(
        local_backend.cli_path()) is False
    assert "runtime/whisper-cli" in recent_log(50)


def test_cli_dead_candidate_skipped_for_the_session(
        local_backend, config, monkeypatch, tmp_path):
    """A CLI that 0xC0000005s on model load is not retried per utterance.

    The 0.4.360 report: CUDA died after 18s of loading, every attempt.
    """
    import subprocess

    from pathlib import Path as _Path

    cuda = _Path(config.config_dir) / "runtime" / "cuda" / "whisper-cli.exe"
    plain = _Path(config.config_dir) / "runtime" / "plain" / "whisper-cli.exe"
    for cli in (cuda, plain):
        cli.parent.mkdir(parents=True, exist_ok=True)
        cli.write_text("cli")
    model = _Path(config.config_dir) / "models" / "ggml-base.en-q8_0.bin"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("model")
    local_backend.config.model_name = "ggml-base.en-q8_0"
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"\x00" * 32000)
    attempts = []

    def fake_run(cmd, **k):
        if "--help" in cmd:
            return types.SimpleNamespace(
                returncode=0,
                stdout="--output-txt --output-file -m -f", stderr="")
        attempts.append(_Path(cmd[0]).parent.name)
        if "cuda" in cmd[0]:
            return types.SimpleNamespace(returncode=3221225477,
                                          stdout="", stderr="")
        for i, part in enumerate(cmd):
            if part == "--output-file":
                _Path(cmd[i + 1] + ".txt").write_text("from plain\n")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(local_backend, "cli_paths", lambda: [cuda, plain])
    assert local_backend.transcribe_file_cli(str(wav)) == "from plain"
    assert local_backend.transcribe_file_cli(str(wav)) == "from plain"
    assert attempts == ["cuda", "plain", "plain"]


def _shared_env(monkeypatch, tmp_path):
    """Point the machine-wide store at a tmp dir."""
    shared = tmp_path / "shared"
    monkeypatch.setenv("WHISPER_FLOW_SHARED_DIR", str(shared))
    return shared


def test_shared_engine_preferred_over_downloaded(
        local_backend, config, monkeypatch, tmp_path):
    """Admin-written beats app-downloaded: provenance decides.

    Same bytes in %PROGRAMDATA% outrank the AppData copy, which is the
    whole point of seeding the shared store on a machine whose endpoint
    protection kills user-profile binaries.
    """
    shared = _shared_env(monkeypatch, tmp_path)
    user_cuda = (Path(config.config_dir) / "runtime" / "cuda"
                 / local_backend._exe_name)
    user_cuda.parent.mkdir(parents=True, exist_ok=True)
    user_cuda.write_text("user")
    shared_cuda = shared / "runtime" / "cuda" / local_backend._exe_name
    shared_cuda.parent.mkdir(parents=True, exist_ok=True)
    shared_cuda.write_text("shared")
    (Path(config.config_dir) / "runtime" / "engine.kind").write_text("cuda12")

    assert local_backend.installed_engine() == "cuda12"
    assert local_backend.server_exe == shared_cuda
    assert "shared store" in local_backend.describe()


def test_shared_engine_used_when_nothing_downloaded(
        local_backend, config, monkeypatch, tmp_path):
    shared = _shared_env(monkeypatch, tmp_path)
    exe = shared / "runtime" / local_backend._exe_name
    exe.parent.mkdir(parents=True, exist_ok=True)
    exe.write_text("shared")
    assert local_backend.installed_engine() == "cpu"
    assert local_backend.server_exe == exe


def test_seed_shared_store_copies_engine_and_models(
        local_backend, config, monkeypatch, tmp_path):
    """The seeder copies engines whole, models as-is, state never."""
    shared = _shared_env(monkeypatch, tmp_path)
    runtime = Path(config.config_dir) / "runtime"
    (runtime / "cuda").mkdir(parents=True)
    (runtime / "cuda" / local_backend._exe_name).write_text("cuda")
    (runtime / "cuda" / "cublas64_12.dll").write_text("dll")
    (runtime / local_backend._exe_name).write_text("cpu")
    (runtime / "engine.kind").write_text("cuda12")
    (runtime / "install.lock").write_text("x")
    (runtime / "cli-mode").write_text("x")
    (runtime / "engine-doctor.log").write_text("x")
    (runtime / "half.zip.part").write_text("x")
    (runtime / "ggml-cpu-x.dll.off").write_text("x")
    models = Path(config.config_dir) / "models"
    models.mkdir()
    (models / "ggml-base.en-q8_0.bin").write_text("model")

    ok, message = local_backend.seed_shared_store()

    assert ok, message
    assert (shared / "runtime" / "cuda" / local_backend._exe_name).exists()
    assert (shared / "runtime" / "cuda" / "cublas64_12.dll").exists()
    assert (shared / "runtime" / local_backend._exe_name).exists()
    assert (shared / "runtime" / "engine.kind").read_text(
        encoding="utf-8") == "cuda12"
    assert (shared / "models" / "ggml-base.en-q8_0.bin").exists()
    for junk in ("install.lock", "cli-mode", "engine-doctor.log",
                 "half.zip.part", "ggml-cpu-x.dll.off"):
        assert not (shared / "runtime" / junk).exists()
        assert not (shared / "runtime" / "cuda" / junk).exists()
    assert local_backend.shared_store_seeded() is True


def test_seed_shared_store_empty_is_honest(local_backend, config,
                                           monkeypatch, tmp_path):
    _shared_env(monkeypatch, tmp_path)
    ok, message = local_backend.seed_shared_store()
    assert ok is False
    assert message


def test_is_admin_returns_a_bool():
    from whisper_flow.backend import is_admin
    assert isinstance(is_admin(), bool)


def test_working_cli_is_tried_first(local_backend, config, tmp_path):
    """The doctor's (or a transcription's) proven decoder outranks CUDA."""
    import sys as _sys

    from pathlib import Path as _Path

    name = "whisper-cli.exe" if _sys.platform == "win32" else "whisper-cli"
    cuda = _Path(config.config_dir) / "runtime" / "cuda" / name
    plain = _Path(config.config_dir) / "runtime" / "plain" / name
    for cli in (cuda, plain):
        cli.parent.mkdir(parents=True, exist_ok=True)
        cli.write_text("cli")
    assert [p.parent.name for p in local_backend.cli_paths()] == [
        "cuda", "plain"]
    local_backend._record_working_cli(plain)
    assert [p.parent.name for p in local_backend.cli_paths()] == [
        "plain", "cuda"]


# ------------------------------------------------- forensics honesty
def test_event_log_reader_names_a_missing_reader(monkeypatch):
    import sys

    from whisper_flow import backend as backend_module

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module.platform, "system",
                        lambda: "Windows")
    monkeypatch.setitem(sys.modules, "win32evtlog", None)
    # A None entry makes `import win32evtlog` raise ImportError.
    reason = backend_module.event_log_reader()
    assert reason is not None and "win32evtlog" in reason


def test_event_log_reader_ok_when_importable(monkeypatch):
    import sys
    import types

    from whisper_flow import backend as backend_module

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(backend_module.platform, "system",
                        lambda: "Windows")
    monkeypatch.setitem(sys.modules, "win32evtlog",
                        types.ModuleType("win32evtlog"))
    assert backend_module.event_log_reader() is None


def test_event_log_reader_off_windows(monkeypatch):
    import sys

    from whisper_flow import backend as backend_module

    monkeypatch.setattr(sys, "platform", "linux")
    assert backend_module.event_log_reader() == "not Windows"


@pytest.fixture
def spawn_backend(local_backend, config, monkeypatch):
    """Exercise lifecycle with real paths and a controlled child process."""
    from unittest.mock import Mock

    _install_engine(local_backend, config)
    monkeypatch.setattr(backend_module, 'stop_managed_strays', lambda *a: None)
    monkeypatch.setattr(backend_module, 'stop_port_whisper_servers', lambda *a: None)
    monkeypatch.setattr(backend_module, '_verify_model_file', lambda *a: True)
    monkeypatch.setattr(backend_module, '_is_engine_healthy', lambda *a: True)
    monkeypatch.setattr(backend_module, '_is_vcredist_available', lambda: True)
    monkeypatch.setattr(backend_module, 'detect_accelerator', lambda: 'cpu')
    monkeypatch.setattr(backend_module, '_adopt_into_job', lambda *a: None)
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(backend_module.subprocess, 'Popen', popen)
    monkeypatch.setattr(local_backend, '_pick_port', lambda: 18081)
    return local_backend, process, popen


def test_start_timeout_reaps_child_before_retry(spawn_backend, monkeypatch):
    backend, process, popen = spawn_backend
    monkeypatch.setattr(backend, '_wait_until_ready', lambda **kw: False)
    assert backend.start() is None
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=5)
    assert backend._process is None
    assert backend._active_port is None
    monkeypatch.setattr(backend, '_wait_until_ready', lambda **kw: True)
    assert backend.start() == 'http://127.0.0.1:18081'
    assert popen.call_count == 2


def test_stop_waits_after_forced_kill(spawn_backend):
    backend, process, _ = spawn_backend
    backend._process = process
    process.wait.side_effect = [TimeoutError(), 0]
    backend.stop()
    process.kill.assert_called_once()
    assert process.wait.call_count == 2
    assert backend._process is None


def test_spawn_uses_repaired_engine_not_quarantined_path(
        spawn_backend, config, monkeypatch):
    backend, _, popen = spawn_backend
    original = backend.server_exe
    repaired = original.parent / 'cpu' / backend._exe_name
    repaired.parent.mkdir()
    repaired.write_text('repaired')
    monkeypatch.setattr(backend_module, '_is_engine_healthy',
                        lambda path: path == repaired)
    monkeypatch.setattr(backend, '_quarantine_faulty_engine', lambda *a: None)

    def repair():
        monkeypatch.setattr(LocalBackend, 'server_exe', property(lambda self: repaired))
        return True

    monkeypatch.setattr(backend, 'ensure_cpu_engine', repair)
    monkeypatch.setattr(backend, '_wait_until_ready', lambda **kw: True)
    assert backend.start() is not None
    assert popen.call_args.args[0][0] == str(repaired)
    assert popen.call_args.kwargs['cwd'] == str(repaired.parent)


def test_gpu_fallback_respects_download_prohibition(local_backend, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(local_backend, 'start', lambda *a, **kw: None)
    monkeypatch.setattr(local_backend, 'engine_is_gpu', lambda: True)
    monkeypatch.setattr(local_backend, '_cpu_fallback_model', lambda *a: 'ggml-base.en-q8_0')
    monkeypatch.setattr(local_backend, 'is_installed', lambda *a: True)
    monkeypatch.setattr(local_backend, '_quarantine_faulty_engine', lambda: None)
    ensure = Mock(return_value=False)
    monkeypatch.setattr(local_backend, 'ensure_cpu_engine', ensure)
    assert local_backend.start_with_fallback('ggml-large-v3-turbo', allow_download=False) is None
    ensure.assert_called_once_with(allow_download=False)


def test_crash_repair_does_not_download_during_dictation(local_backend, monkeypatch):
    from unittest.mock import Mock

    repair = Mock()
    monkeypatch.setattr(local_backend, '_reinstall_cpu_engine', repair)
    for _ in range(3):
        assert local_backend.note_crash(0xC0000005, allow_download=False) is False
    repair.assert_not_called()
    assert local_backend.note_crash(0xC0000005) is True
    repair.assert_called_once()


@pytest.mark.parametrize('status', [500, 503])
def test_readiness_retries_server_errors(local_backend, monkeypatch, status):
    from unittest.mock import Mock
    import http.client

    connection = Mock()
    connection.getresponse.side_effect = [types.SimpleNamespace(status=status),
                                           types.SimpleNamespace(status=200)]
    monkeypatch.setattr(http.client, 'HTTPConnection', Mock(return_value=connection))
    monkeypatch.setattr(backend_module.time, 'sleep', lambda _: None)
    assert local_backend._wait_until_ready(timeout=1, quiet_period=0)
    assert connection.request.call_count == 2
    connection.request.assert_called_with('GET', '/health')


def test_live_child_is_not_ready_until_probe_completes(spawn_backend, monkeypatch):
    backend, _, _ = spawn_backend

    def probe(**kwargs):
        assert backend._process.poll() is None
        assert backend.is_ready is False
        return True

    monkeypatch.setattr(backend, '_wait_until_ready', probe)
    assert backend.start() is not None
    assert backend.is_ready is True
    backend.stop()
    assert backend.is_ready is False
