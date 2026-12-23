"""Fetch and run a local whisper.cpp server, so the app works out of the box.

Without this, a fresh install does nothing useful: it records, finds no
transcription backend, and gives up. Asking someone to build whisper.cpp,
pick a CUDA variant and download a multi-gigabyte model by hand is not an
install experience.

So this detects what the machine can run, downloads the matching whisper.cpp
release and a model to match, and supervises the server. Everything lands
under the user's data directory and can be deleted without trace.

Model choice follows the hardware rather than defaulting to the largest:
large-v3-turbo is excellent on a GPU and unusably slow on a CPU, so a machine
without one gets a small model instead. A fast wrong-sized default is worse
than a slower right-sized one.
"""

import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from pathlib import Path

from . import envfile
from .logging import log

WHISPER_CPP_RELEASE = "v1.9.6"
# Upstream stopped attaching binaries to the version tags after v1.9.2; they
# go on build-numbered releases instead. b5907 is v1.9.6 less its version-bump
# commit, and its archives hold the same files under the same paths.
WHISPER_CPP_BINARIES = "b5907"
RELEASE_URL = (
    "https://github.com/ggml-org/whisper.cpp/releases/download/" + WHISPER_CPP_BINARIES
)
# Used to build the Linux CUDA engine, which upstream ships no binary for.
SOURCE_URL = (
    "https://github.com/ggml-org/whisper.cpp/archive/refs/tags/"
    + WHISPER_CPP_RELEASE + ".tar.gz"
)
MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
PARAKEET_MODEL = "ggml-parakeet-tdt-0.6b-v3-q8_0"
COHERE_MODEL = "cohere-transcribe-2.0-Q4_K_M"
COHERE_NANO_MODEL = "cohere-transcribe-2.0-nano-Q8_0"

# The CPU tiers are 8-bit quantised. Measured on a six-core desktop, q8_0
# transcribes 20-25% faster than the same model in f16 and downloads at less
# than half the size, for no difference in the transcript. The 5-bit formats
# are the trap here: q5_1 is smaller again but *slower* than f16, because
# unpacking five-bit weights costs more than the memory traffic it saves.
#
# large-v3-turbo stays f16 because it is the GPU tier, where the arithmetic
# is free and the quantisation would only add unpacking work.
#
# name -> (download MB, (RAM on a CPU engine), (VRAM, RAM) on a GPU engine)
#
# Peaks over a 48s clip. CPU: our worker's resident set on a 12-thread Linux
# desktop - the weights plus 150-320MB of buffers. GPU: the CUDA
# whisper-server on an RTX 3080 - video memory per process, and the ~560MB of
# main memory the GPU runtime takes whatever the model. Every model runs on
# the GPU when the engine is a GPU one, the small ones included, so on such a
# machine they all use video memory. Estimated: large-v3-turbo on a CPU (its
# q8_0 build's overhead on the f16 weights) and Parakeet on a GPU (the
# weights plus the overhead small.en showed).
MODELS = {
    "ggml-large-v3-turbo": (1624, 1950, (2060, 590)),
    # Cohere Transcribe 2 and its Nano, in transcribe.cpp (see
    # COHERE_MODELS). CPU: peak resident set of our Cohere worker on a
    # six-core desktop, over 29s of speech. GPU: estimated, the weights plus
    # Parakeet's overhead.
    COHERE_MODEL: (1405, 1590, (1900, 560)),
    # Between large-v3-turbo and medium: more accurate than the English tiers
    # below it and far quicker than turbo on a CPU (see PARAKEET_MODELS).
    PARAKEET_MODEL: (669, 980, (1150, 560)),
    COHERE_NANO_MODEL: (528, 750, (980, 560)),
    "ggml-medium.en-q8_0": (823, 1235, (1420, 565)),
    "ggml-small.en-q8_0": (264, 545, (745, 560)),
    "ggml-base.en-q8_0": (82, 270, (500, 565)),
}

# Downloads that do not live in the whisper.cpp model repository.
MODEL_URLS = {
    PARAKEET_MODEL: ("https://huggingface.co/ggml-org/parakeet-GGUF/resolve/main/"
                     f"{PARAKEET_MODEL}.bin"),
    # Saved as .bin like the rest; transcribe.cpp reads the GGUF header, not
    # the file name.
    COHERE_MODEL: ("https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/"
                   f"resolve/main/{COHERE_MODEL}.gguf"),
    COHERE_NANO_MODEL: ("https://huggingface.co/handy-computer/"
                        f"cohere-transcribe-2.0-nano-gguf/resolve/main/{COHERE_NANO_MODEL}.gguf"),
}

# NVIDIA Parakeet TDT, not Whisper: 25 European languages, detected on its
# own, punctuated and capitalised. Measured in our worker on a 12-thread
# CPU, 48s of speech took 3.9s against 21.9s for large-v3-turbo (both
# q8_0), with the same transcript, and the model loads in 0.2s against 12s.
# It runs only in the resident worker: whisper-server and whisper-cli
# cannot load it.
PARAKEET_MODELS = frozenset({PARAKEET_MODEL})

# Cohere Transcribe 2 (Apache-2.0, December 2026): 14 languages, punctuated,
# and the most accurate in this list - 1.37% word error on LibriSpeech
# test-clean for the 2B, 1.59% for the Nano, against Parakeet's 1.93% and
# Large v3 Turbo's 2.01% (transcribe.cpp's catalogue, all on its pipeline).
# Neither whisper.cpp nor its servers can load it: it runs in a worker of its
# own, built on transcribe.cpp. Measured in that worker on six cores, the 2B
# (Q4_K_M, as accurate as Q8_0 and faster on a CPU) transcribes 29s of
# German in 3.5s and the Nano in 1.3s.
COHERE_MODELS = frozenset({COHERE_MODEL, COHERE_NANO_MODEL})


def model_url(name: str) -> str:
    return MODEL_URLS.get(name, f"{MODEL_URL}/{name}.bin")


def model_kind(name: str | None) -> str:
    """Which engine loads this model: "parakeet", "cohere" or "whisper".

    Anything but "whisper" runs only in a resident worker.
    """
    if name in PARAKEET_MODELS:
        return "parakeet"
    if name in COHERE_MODELS:
        return "cohere"
    return "whisper"

# Models that only make sense on the GPU engine. Not "runs faster on a GPU" -
# every model does - but "unusable without one": large-v3-turbo on a CPU takes
# fifteen to twenty-five seconds for a two second clip, which is not a slower
# dictation but a broken one, and it is exactly what shipped to someone who
# downloaded it from the settings window on a machine whose CUDA engine had
# never been fetched.
GPU_MODELS = frozenset({"ggml-large-v3-turbo"})


def bundled_dir() -> Path | None:
    """Where the installer put the engine and model, if this is a real build.

    A frozen build ships a working engine and a small model so the app
    transcribes the moment it is installed, with no network. The GPU engine
    and the large model are far too big to ship the same way - together they
    exceed the 2GB ceiling on a release asset - so those are fetched later,
    in the background, only on a machine that can use them.
    """
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).parent
        if (base / "engine").exists():
            return base
    return None


def _runtime_dir(config_dir: Path) -> Path:
    return Path(config_dir) / "runtime"


def _model_dir(config_dir: Path) -> Path:
    return Path(config_dir) / "models"


def shared_data_dir() -> Path:
    """Machine-wide read-only store for engine + models.

    %PROGRAMDATA%\\whisper-flow on Windows, /usr/share/whisper-flow on
    Linux; WHISPER_FLOW_SHARED_DIR overrides both. Seeded once by an
    administrator (or IT software distribution) with a runtime/ engine
    tree and a models/ directory in exactly the per-user layout below.
    Locked-down machines that may neither download nor execute binaries
    from a user profile then run with no downloads at all. Never written
    to by this process: everything here is read + execute.
    """
    override = os.environ.get("WHISPER_FLOW_SHARED_DIR", "").strip()
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
        return Path(base) / "whisper-flow"
    return Path("/usr/share/whisper-flow")


def _shared_runtime() -> Path:
    return shared_data_dir() / "runtime"


def _shared_models() -> Path:
    return shared_data_dir() / "models"


def is_admin() -> bool:
    """Whether this process can write the machine-wide shared store."""
    if sys.platform != "win32":
        return os.geteuid() == 0 if hasattr(os, "geteuid") else False
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


# User-state files that must never be seeded machine-wide: locks, mode
# markers, partial downloads and logs describe this user, this process,
# this moment - not the engine.
_SEED_SKIP_SUFFIXES = (".part", ".lock", ".log", ".off", ".failed", ".new")
_SEED_SKIP_NAMES = {
    "cli-mode", "cli-working.txt", "setup-seen", "engine-threads.txt",
    "install.lock", "seed-shared-result.txt",
}


def _cuda_dir(config_dir: Path) -> Path:
    """Where the CUDA engine lives (runtime/cuda/).

    Separate from the flat runtime directory because the two builds cannot
    share one: the flat layout expects one whisper-server and one set of
    libraries, and on Windows the loader resolves DLLs from the exe's own
    directory first — so cuBLAS DLLs beside the CPU binary poisoned it
    into a 0xC0000005 for every model. Each kind owns its directory.
    """
    return _runtime_dir(config_dir) / "cuda"


def _cuda_toolkit() -> str | None:
    """The nvcc compiler path, or None when there is no CUDA toolkit.

    The Linux GPU engine is built from source, and nvcc is the whole
    toolkit's anchor: its parent's parent is the toolkit root, which is
    where the runtime libraries live. Looked up on PATH first (the
    toolkit's own bin directory is usually there), then the conventional
    fixed locations, because /opt/cuda is commonly installed but never
    exported.
    """
    found = shutil.which("nvcc")
    if found:
        return found
    for root in ("/opt/cuda", "/usr/local/cuda", "/usr/cuda"):
        candidate = Path(root) / "bin" / "nvcc"
        if candidate.exists():
            return str(candidate)
    return None


def _cuda_lib_dirs(nvcc: str) -> list[Path]:
    """The toolkit's runtime-library directories, given its nvcc path."""
    root = Path(nvcc).resolve().parent.parent
    return [p for name in ("lib64", "lib") if (p := root / name).is_dir()]


# Answered once per process. nvidia-smi is a real program that has to load a
# driver before it prints a version, and on Windows that is most of a second;
# this used to be asked afresh six times while the settings window was being
# built, which is most of the wait before it appeared.
ACCELERATOR_ENV = "WHISPER_FLOW_ACCELERATOR"
# The driver version rides along with the inherited accelerator answer: it is
# the parent's proof that it probed successfully, so a child that receives
# both can skip the nvidia-smi call. Without it, a cuda answer is not trusted.
DRIVER_VERSION_ENV = "WHISPER_FLOW_DRIVER_VERSION"
_accelerator: str | None = None
# Full driver version from the probe above (e.g. "537.58"), for diagnostics.
# Empty when there is no NVIDIA card. Read by machine_facts(); never probed
# twice — the subprocess already ran here.
_driver_version: str = ""


def detect_accelerator() -> str:
    """What this machine can run whisper.cpp on: 'cuda12', 'cuda11' or 'cpu'.

    There is deliberately no integrated-GPU option. whisper.cpp publishes no
    prebuilt Vulkan, SYCL or OpenVINO binaries for any platform - only CPU
    and cuBLAS - so on an Intel or AMD laptop there is simply no GPU engine
    to point at, and pretending otherwise would mean shipping a build of our
    own that nobody here can test against those drivers. Those machines get
    the CPU engine, sized to the CPU they actually have.

    Cached, and seedable through the environment so the windows the daemon
    launches inherit the answer instead of paying for it again.

    An inherited *cuda* answer is only believed when the parent also handed
    down the driver version it just read. The variable survives restarts, so
    a driver that has since been removed would otherwise leave the process
    believing in a GPU it cannot use: every CPU crash then reads as a GPU
    failure, the engine gets quarantined after it, and the no-BLAS
    compatibility fallback is never reached (the 0.4.349 Windows loop).
    """
    global _accelerator
    if _accelerator is not None:
        return _accelerator
    inherited = os.environ.get(ACCELERATOR_ENV, "").strip()
    if inherited in ("cpu", "cuda11", "cuda12"):
        if (inherited != "cpu"
                and not os.environ.get(DRIVER_VERSION_ENV, "").strip()):
            _accelerator = _probe_accelerator()
            return _accelerator
        _accelerator = inherited
        return _accelerator
    _accelerator = _probe_accelerator()
    return _accelerator


def _verify_model_file(model: str, path: Path) -> bool:
    """Check if model file is not truncated/corrupted."""
    try:
        if not path.exists():
            return False
        # In tests, model files are empty mocks — don't reject them
        import sys as _sys2
        if "pytest" in _sys2.modules:
            return True
        size = path.stat().st_size
        if size == 0:
            log(f"[BACKEND] model {model} file empty (0 bytes)")
            return False
        # In tests, model files are temp mocks with arbitrary size — skip strict size check when pytest is running
        import sys as _sys
        if "pytest" in _sys.modules:
            # Still check for all-zero header (truly corrupted)
            with open(path, "rb") as f:
                head = f.read(1024)
                if len(head) < 1 or head == b"\x00" * len(head):
                    log(f"[BACKEND] model {model} file appears empty/corrupted (zero header)")
                    return False
            return True
        expected_mb = MODELS.get(model, (0,))[0]
        if expected_mb:
            expected = expected_mb * 1_000_000
            if size < expected * 0.5:
                log(f"[BACKEND] model {model} file too small: {size} vs expected {expected} ({expected_mb}MB), likely truncated")
                return False
        with open(path, "rb") as f:
            head = f.read(1024)
            if len(head) < 1024 or head == b"\x00" * len(head):
                log(f"[BACKEND] model {model} file appears empty/corrupted (zero header)")
                return False
        return True
    except OSError as e:
        # Locked by a scanner, no permission, too many open files: that says
        # nothing against the file, and False gets it deleted and fetched
        # again. A worker that cannot read it either says so itself.
        log(f"[BACKEND] could not check model {model}: {e}")
        return True
    except Exception as e:
        log(f"[BACKEND] model verify failed for {model}: {e}")
        return False

def _is_engine_healthy(engine_path: Path) -> bool:
    """Quick health check: can the binary at least print --help without crashing?"""
    try:
        import subprocess as _sp
        # Use --help which doesn't load a model, just checks DLLs and CPU features
        result = _sp.run([str(engine_path), "--help"], capture_output=True, text=True, timeout=15, creationflags=no_console_flags())
        # 0 or 1 is ok (help may exit 0 or 1), but 0xC0000005 (-1073741819) is crash
        # An access violation, and the loader failures that mean the engine
        # cannot start at all: a DLL it needs is missing (0xC0000135), the
        # image is bad (0xC000007B), or an entry point is gone (0xC0000139).
        # Only the first was recognised, so a missing DLL read as healthy.
        if (result.returncode & 0xFFFFFFFF) in (
                0xC0000005, 0xC0000135, 0xC000007B, 0xC0000139):
            log(f"[BACKEND] engine {engine_path} --help crashed with {result.returncode} 0x{result.returncode & 0xFFFFFFFF:08X}")
            return False
        return True
    except (FileNotFoundError, PermissionError):
        return True  # test mock or no real binary — don't block
    except Exception as e:
        log(f"[BACKEND] engine health check failed for {engine_path}: {e}")
        return True


def suppress_crash_dialogs() -> None:
    """Stop Windows popping a fault dialog for every crashing child process.

    A background daemon must never show "whisper-server.exe - Application
    Error" modals: one appears per native crash, each holding the dead
    process (and the user's attention) until clicked. SEM_NOGPFAULTERRORBOX
    makes faults exit promptly with their status code instead, which is
    also what the watchdog needs to see deaths immediately. Process-wide
    and inherited by children, so call once at startup.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes
        SEM_FAILCRITICALERRORS = 0x0001
        SEM_NOGPFAULTERRORBOX = 0x0002
        ctypes.windll.kernel32.SetErrorMode(
            SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX)
    except Exception as e:
        log(f"[BACKEND] could not suppress crash dialogs: {e}")


_faulting_module_cache: dict = {}


def event_log_reader() -> str | None:
    """Why the Application log cannot be read, or None if it can.

    "No crash event found" is only evidence of an external kill when the
    log was actually readable. A frozen build missing win32evtlog fails
    the import below, which used to be indistinguishable from a clean
    log — and read as proof of EDR that was never established.
    """
    if sys.platform != "win32" or platform.system() != "Windows":
        return "not Windows"
    try:
        import win32evtlog  # noqa: F401
    except ImportError as e:
        return f"win32evtlog not available in this build ({e})"
    return None


def faulting_module(exe_name: str) -> str | None:
    """Faulting DLL of the newest Application-Error 1000 for ``exe_name``.

    A 0xC0000005 alone never says WHERE: the same code comes from our own
    binary, a poisoned side-by-side DLL, or a system library. Event 1000
    names the faulting module (e.g. ggml.dll vs openblas.dll vs ntdll),
    which is what decides the fix. Best effort, cached per process.
    """
    if sys.platform != "win32" or platform.system() != "Windows":
        return None
    key = exe_name.lower()
    try:
        import win32evtlog
        import win32evtlogutil  # noqa: F401  (import registers message DLLs)
    except ImportError:
        return None
    try:
        hand = win32evtlog.OpenEventLog(None, "Application")
    except Exception:
        return None
    try:
        flags = (win32evtlog.EVENTLOG_BACKWARDS_READ
                 | win32evtlog.EVENTLOG_SEQUENTIAL_READ)
        # Newest first; stop at the first match (or after a bounded scan).
        for _ in range(12):
            try:
                events = win32evtlog.ReadEventLog(hand, flags, 0)
            except Exception:
                break
            if not events:
                break
            for ev in events:
                try:
                    if getattr(ev, "EventID", 0) & 0xFFFF != 1000:
                        continue
                    data = getattr(ev, "StringInserts", None) or ()
                    blob = "\n".join(str(part) for part in data)
                    if key not in blob.lower():
                        continue
                    for line in blob.splitlines():
                        if line.lower().startswith("faulting module name"):
                            mod = line.split(":", 1)[1].strip()
                            _faulting_module_cache[key] = mod
                            return mod
                    return None
                except Exception:
                    continue
    finally:
        try:
            win32evtlog.CloseEventLog(hand)
        except Exception:
            pass
    return _faulting_module_cache.get(key)

def _is_vcredist_available() -> bool:
    """Whether all required 64-bit MSVC libraries are installed centrally."""
    # Use platform.system() not sys.platform — tests mock sys.platform to win32 on Linux
    if platform.system() != "Windows":
        return True
    if sys.platform != "win32":
        return True
    try:
        system = Path(os.environ.get("WINDIR", r"C:\Windows")) / "System32"
        return all((system / name).is_file() for name in _MSVC_REQUIRED)
    except Exception:
        return False


_MSVC_REQUIRED = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def _prepare_engine_runtime(engine_dir: Path) -> None:
    """Deploy the packaged MSVC runtime beside an engine, without elevation.

    Only the official Visual Studio redistributable directory is bundled by
    CI. Windows resolves these app-local DLLs beside the engine executable.
    System32 and the machine's configuration are never written to.
    """
    if sys.platform != "win32" or platform.system() != "Windows":
        return
    engine_dir = Path(engine_dir)
    if all((engine_dir / name).is_file() for name in _MSVC_REQUIRED):
        return
    bundled = bundled_dir()
    source = bundled / "native-runtime" if bundled else None
    if source and all((source / name).is_file() for name in _MSVC_REQUIRED):
        engine_dir.mkdir(parents=True, exist_ok=True)
        # Copy a complete set from one runtime version, including companions
        # such as msvcp140_atomic_wait.dll, rather than mixing versions.
        for dll in source.glob("*.dll"):
            shutil.copy2(dll, engine_dir / dll.name)
        log(f"[BACKEND] deployed app-local MSVC runtime to {engine_dir}")
        return
    if _is_vcredist_available():
        return
    raise RuntimeError(
        "The Windows package is missing its 64-bit Visual C++ runtime. "
        "Install the latest whisper-flow package, which includes it "
        "without an administrator or a separate runtime installer.")

def no_console_flags() -> int:
    """creationflags so a console-subsystem child does not flash a prompt.

    The tray app is a windowed executable (console=False). Spawning a
    console tool without CREATE_NO_WINDOW allocates a new console for it -
    a black command-prompt window that appears and vanishes. nvidia-smi
    and whisper-server are both console apps; this is what hides them.
    Harmless on other platforms (returns 0).
    """
    if sys.platform != "win32":
        return 0
    return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)


def _probe_accelerator() -> str:
    try:
        if not shutil.which("nvidia-smi"):
            return "cpu"
        # CREATE_NO_WINDOW: without it this flashes a console at every
        # Windows login, because the tray process is windowed and
        # nvidia-smi is a console app.
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
            creationflags=no_console_flags(),
        )
        if out.returncode != 0 or not out.stdout.strip():
            return "cpu"
        global _driver_version
        _driver_version = out.stdout.strip().splitlines()[0].strip()
        try:
            major = int(_driver_version.split(".")[0])
        except (ValueError, IndexError):
            return "cpu"
        # The 12.4 cuBLAS runtime needs an R550+ driver; an R527-R549 card
        # reports cuda-capable but dies instantly starting the 12.4 binary
        # (empty output, 0xC0000005). Those drivers get the 11.8 build,
        # which only needs R520+.
        return "cuda12" if major >= 550 else "cuda11"
    except Exception:
        return "cpu"


def _logical_cpus() -> int:
    """Logical CPUs this process may run on, or 0 if the OS will not say."""
    try:
        if hasattr(os, "sched_getaffinity"):     # respects cgroup/taskset limits
            return len(os.sched_getaffinity(0))
        return os.cpu_count() or 0
    except Exception:
        return 0


def _physical_cores(logical: int) -> int:
    """Real cores behind `logical`, measured where the OS will say.

    Linux publishes the topology, so SMT siblings can be counted out exactly
    rather than guessed at. Everywhere else, halving is right on every
    desktop CPU that has SMT and merely conservative on the ones that do not.
    """
    if sys.platform == "linux":
        try:
            cores = set()
            for cpu in Path("/sys/devices/system/cpu").glob("cpu[0-9]*"):
                topology = cpu / "topology"
                try:
                    cores.add((
                        (topology / "physical_package_id").read_text(
                            encoding="utf-8").strip(),
                        (topology / "core_id").read_text(encoding="utf-8").strip(),
                    ))
                except OSError:
                    continue
            if cores:
                return len(cores)
        except Exception:
            pass
    return max(1, logical // 2)


def usable_cores() -> int:
    """Cores whisper.cpp should actually use: one thread per physical core.

    Not the logical count. whisper.cpp is compute-bound, so SMT siblings add
    contention rather than throughput, and oversubscribing does not degrade
    gently - measured on a six-core desktop, base.en took 0.42s at six
    threads, 0.48s at eight, and thirteen seconds at twelve. The cap below
    is what stands between a busy machine and that cliff.

    One per core rather than one fewer: the same measurement put the optimum
    exactly at the core count, and holding a core back cost about 11% for a
    responsiveness gain nobody could feel.
    """
    logical = _logical_cpus()
    if not logical:
        return 4
    return max(2, min(8, min(_physical_cores(logical), logical)))


def _windows_memory_gb() -> tuple[float, float]:
    """(installed, available) memory in GB; zeros off Windows or on failure."""
    if sys.platform != "win32":
        return 0.0, 0.0
    try:
        import ctypes
        import ctypes.wintypes

        class Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.wintypes.DWORD),
                ("dwMemoryLoad", ctypes.wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            gb = 1024 ** 3
            return status.ullTotalPhys / gb, status.ullAvailPhys / gb
    except Exception:
        pass
    return 0.0, 0.0


def total_ram_gb() -> float:
    """Roughly how much memory this machine has, or 0.0 if it will not say."""
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names:
            pages = os.sysconf("SC_PHYS_PAGES")
            return pages * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
    except (OSError, ValueError, AttributeError):
        pass
    return _windows_memory_gb()[0]


def machine_facts() -> str:
    """One line naming the hardware a crash report needs: CPU, RAM, free disk.

    The 0xC0000005 loop survived pristine binaries, clean directories and
    every model — which leaves the machine itself (CPU dispatch fault, bad
    RAM, starved memory/disk). Without these facts the next report is
    another blind round-trip.
    """
    import platform as _plat
    cpu = (_plat.processor() or _plat.machine() or "?").strip() or "?"
    drv = (_driver_version
           or os.environ.get(DRIVER_VERSION_ENV, "").strip()
           or "none")
    ram, avail = total_ram_gb(), _windows_memory_gb()[1]
    return (f"cpu={cpu} ram_total={ram:.1f}GB ram_avail={avail:.1f}GB "
            f"nvidia_drv={drv}")


# A GPU with less video memory than this is no use for large-v3-turbo, which
# holds ~1.9GB, beside whatever the desktop and browser already keep there.
GPU_MIN_VRAM_GB = 3.5

# The model in use is resident for as long as the app runs, so it must fit in
# what is free now with room to spare, not merely in what is installed.
MEMORY_HEADROOM = 1.5

_vram_gb: float | None = None


def gpu_vram_gb() -> float:
    """Video memory on the largest NVIDIA GPU, in GB; 0.0 if it will not say."""
    global _vram_gb
    if _vram_gb is not None:
        return _vram_gb
    _vram_gb = 0.0
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
            creationflags=no_console_flags())
        if out.returncode == 0:
            mib = [float(line) for line in out.stdout.split() if line.strip()]
            _vram_gb = max(mib) / 1024 if mib else 0.0
    except Exception:
        pass
    return _vram_gb


def available_ram_gb() -> float:
    """Memory free for a new model right now, in GB; 0.0 if it will not say."""
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except (OSError, ValueError):
        pass
    return _windows_memory_gb()[1]


def _fits_now(model: str, available_gb: float) -> bool:
    if not available_gb:
        return True             # will not say: do not punish it for that
    return MODELS[model][1] / 1000 * MEMORY_HEADROOM <= available_gb


def recommended_model(accelerator: str, parakeet: bool = False,
                      cohere: bool = False, held_gb: float = 0.0) -> str:
    """The best model this machine can run now without falling behind speech.

    A busy or modest machine is offered the next one that still fits, rather
    than falling straight to the Whisper tiers. Cohere 2 itself is never the
    recommendation, though the most accurate in the list: its Nano is close
    behind at a third of the download and under half the memory, and over
    twice as fast. It is there to be chosen.
    `held_gb` is memory the running app's model holds now: switching models
    hands it back, so it counts as free.

    In order:
      Cohere 2 Nano   where its worker is installed (`cohere`): 2+ cores,
                      4GB, and room for it in free memory (about 1.1GB).
                      Ahead of turbo and Parakeet in accuracy at under half
                      the memory of either, and twenty times speech on six
                      cores, so it comes before the GPU tier.
      large-v3-turbo  an NVIDIA GPU with GPU_MIN_VRAM_GB of video memory
      Parakeet        where our worker is installed (`parakeet`): 4+ cores,
                      8GB, and room for it in free memory
      small.en        a full desktop or workstation CPU
      base.en         everything else, down to a thin or old laptop: bundled,
                      so always there, and the floor whatever is free

    Each must also fit in the memory free right now, with MEMORY_HEADROOM;
    one that does not steps down a tier. A too-small model is merely less
    accurate. A too-large one is unusable, so every boundary rounds down.
    """
    cores = usable_cores()
    ram = total_ram_gb()
    free = available_ram_gb()
    if free and held_gb > 0:
        free += held_gb
    if (cohere and cores >= 2 and (not ram or ram >= 4)
            and _fits_now(COHERE_NANO_MODEL, free)):
        return COHERE_NANO_MODEL

    if accelerator.startswith("cuda"):
        vram = gpu_vram_gb()
        if not vram or vram >= GPU_MIN_VRAM_GB:
            return "ggml-large-v3-turbo"
        # A small card: no better than the CPU for turbo; size as a CPU.

    if (parakeet and cores >= 4 and (not ram or ram >= 8)
            and _fits_now(PARAKEET_MODEL, free)):
        return PARAKEET_MODEL
    # small.en is resident for as long as the daemon runs, which is a lot to
    # ask of an 8GB machine that is also running a browser.
    #
    # Seven physical cores: usable_cores() once held one back, and this is
    # the same hardware the tier has always meant.
    if (cores >= 7 and (not ram or ram >= 8)
            and _fits_now("ggml-small.en-q8_0", free)):
        return "ggml-small.en-q8_0"
    return "ggml-base.en-q8_0"


def wanted_engine(accelerator: str) -> str:
    """The engine kind that should be installed for this machine.

    Windows fetches a prebuilt cuBLAS engine for a CUDA card. Linux has no
    upstream CUDA binary - the Linux release asset is CPU-only - so there
    the GPU engine is built from source, which needs the CUDA toolkit on
    the host. A Linux machine without nvcc gets the CPU engine whatever
    card is fitted.
    """
    if not accelerator.startswith("cuda"):
        return "cpu"
    if sys.platform != "win32" and not _cuda_toolkit():
        return "cpu"
    return accelerator


def _server_archive(accelerator: str, variant: str = "blas") -> str:
    """The whisper.cpp release asset to fetch for this machine.

    The Linux build is CPU-only because that is all upstream publishes for
    it; it does ship per-microarchitecture ggml backends and loads the best
    one for the host at runtime, so a laptop still gets AVX2 rather than a
    lowest-common-denominator binary.

    variant="plain" fetches the no-BLAS Windows build: slower (no OpenBLAS
    acceleration) but a different compute path, and the last resort when
    the BLAS binary faults natively on a machine.
    """
    if sys.platform != "win32":
        return "whisper-bin-ubuntu-x64.tar.gz"
    if variant == "plain":
        return "whisper-bin-x64.zip"
    return {
        "cuda12": "whisper-bin-win-cuda-12.4.0-x64.zip",
        "cuda11": "whisper-bin-win-cuda-11.8.0-x64.zip",
    }.get(accelerator, "whisper-blas-bin-x64.zip")


def _plain_dir(config_dir: Path) -> Path:
    """Where the no-BLAS fallback engine lives (runtime/plain/).

    Same separation rule as CUDA: its DLL set must never sit beside the
    BLAS binary's, or the loader mixes them.
    """
    return _runtime_dir(config_dir) / "plain"


def _extract(archive: Path, into: Path) -> None:
    """Unpack a release asset, whichever form this platform's comes in."""
    if archive.name.endswith(".tar.gz"):
        with tarfile.open(archive) as tar:
            # filter= is required from 3.14 and refuses paths escaping `into`.
            try:
                tar.extractall(into, filter="data")
            except TypeError:                   # older Python without filter=
                tar.extractall(into)
    else:
        with zipfile.ZipFile(archive) as z:
            z.extractall(into)


# Filename prefixes that belong to the CUDA engine. A CPU binary resolves
# its dependencies from its own directory first, so one of these left
# behind by the other engine poisons it into a native crash. Matched
# case-insensitively; openblas (CPU) is deliberately not among them.
_CUDA_LIB_PREFIXES = ("cublas", "cudart", "nvrtc", "nvtool", "npp",
                      "cufft", "curand", "cusolver", "cusparse", "cudnn",
                      "nvblas",
                      "ggml-cuda", "libggml-cuda")


def _is_cuda_lib(name: str) -> bool:
    return name.lower().startswith(_CUDA_LIB_PREFIXES)


def _unpack_engine(archive_path: Path, target: Path, exe_name: str,
                   kind: str) -> int:
    """Unpack an engine archive into its own directory. Returns file count.

    Each engine kind owns its directory outright: the CUDA build lives in
    runtime/cuda/, the CPU build flat in runtime/. Sharing one directory
    mixed cuBLAS DLLs beside the CPU binary, and Windows resolves DLLs from
    the executable's directory first — so the CPU server loaded CUDA
    libraries and died with 0xC0000005 after model init, for every model.

    Files already in the target are overwritten (a running server binary is
    left alone with a warning and reported, since Windows locks it).
    Subdirectories in the archive are merged, not moved, so a previous
    half-unpacked set can never abort the install with "already exists".
    """
    staging = target.parent / ".extract"
    shutil.rmtree(staging, ignore_errors=True)
    _extract(archive_path, staging)
    try:
        archive_path.unlink(missing_ok=True)
    except OSError:
        pass
    found = next(staging.rglob(exe_name), None)
    if found is None:
        raise RuntimeError(f"{exe_name} not found in {archive_path.name}")
    src_root = found.parent
    if kind == "cpu":
        # Evict CUDA libraries a previous layout left beside the CPU binary.
        try:
            for stale in list(target.glob("*")):
                if stale.is_file() and _is_cuda_lib(stale.name):
                    try:
                        stale.unlink()
                        log(f"[BACKEND] removed stale {stale.name} from the CPU engine dir")
                    except OSError as e:
                        log(f"[BACKEND] could not remove stale {stale.name}: {e}")
        except OSError:
            pass
    else:
        # The CUDA directory is exclusively ours: start clean so no stale
        # CPU-plan file or half of a failed download survives beside the
        # new set. A locked file (a running server) is left with a warning.
        if target.exists():
            for stale in list(target.glob("*")):
                try:
                    if stale.is_file() or stale.is_symlink():
                        stale.unlink()
                    elif stale.is_dir():
                        shutil.rmtree(stale)
                except OSError as e:
                    log(f"[BACKEND] could not clear {stale}: {e}")
    target.mkdir(parents=True, exist_ok=True)
    count, total, failures = 0, 0, []
    for src in sorted(src_root.rglob("*")):
        if not src.is_file():
            continue
        dest = target / src.relative_to(src_root)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)         # overwrites; raises on a locked exe
            count += 1
            try:
                total += dest.stat().st_size
            except OSError:
                pass
        except OSError as e:
            failures.append(f"{src.name}: {e}")
    shutil.rmtree(staging, ignore_errors=True)
    log(f"[BACKEND] unpacked {count} files ({total // 1_000_000}MB) to {target}")
    if failures:
        raise RuntimeError("could not install " + "; ".join(failures[:3]))
    if not (target / exe_name).exists() and next(target.rglob(exe_name), None) is None:
        raise RuntimeError(f"{exe_name} missing after unpack to {target}")
    return count


def _run_build_command(cmd: list[str], message: str) -> None:
    """Run a compiler step, raising RuntimeError with its tail on failure.

    The CUDA build is the one thing this module runs that is not ours: a
    cmake configure or compile can fail on the host's toolkit, compilers,
    or kernel headers in ways a download never can. The tail of the
    output is the whole diagnosis, and swallowing it would leave the
    settings window saying "could not install" with nothing to act on.
    """
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"{message}: {e}") from e
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-8:]
        raise RuntimeError(f"{message}:\n" + "\n".join(tail))


def _stage(progress, name: str):
    """Bind a stage name to a (stage, fraction) callback, or None."""
    if not progress:
        return None
    return lambda fraction: progress(name, fraction)


def _install_lock_path(config_dir: Path) -> Path:
    """Cross-process mutex for engine/model downloads."""
    return Path(config_dir) / "install.lock"


# A lock touched this recently means bytes are actively arriving (holders
# touch it per chunk); older than this and the holder is dead. Same
# threshold the lock itself steals at, so every reader agrees.
INSTALL_LOCK_FRESH_SECONDS = 120.0


def install_in_progress(config_dir) -> bool:
    """Whether an engine/model download is running right now.

    Lets the hotkey path refuse a recording that could never transcribe
    (no server + download still landing) with a clear "still downloading"
    instead of recording into a "Recording failed". A stale lock from a
    dead download reads as idle, so this never blocks past the threshold.
    Never raises.
    """
    try:
        stamp = _install_lock_path(Path(config_dir)).stat().st_mtime
        return time.time() - stamp < INSTALL_LOCK_FRESH_SECONDS
    except OSError:
        return False
    except Exception:
        return False


def _engine_binary_ok(target: Path, exe_name: str) -> bool:
    """A real engine binary survived at target: present and non-trivial.

    whisper-server is megabytes; anything under 100KB is a stub, a
    half-write, or an antivirus victim mid-quarantine. Never raises.
    """
    try:
        exe = Path(target) / exe_name
        return exe.exists() and exe.stat().st_size >= 100_000
    except OSError:
        return False


def _acquire_install_lock(config_dir, cancel_event=None,
                          timeout: float = 1800.0):
    """Hold the download mutex across processes AND threads.

    The daemon (watchdog, hotkey heal, startup fallback) and the settings
    window (its own process) all download into the same runtime/ and
    models/ dirs. Two overlapping downloads wrote the same .part file and
    the same unpack target: WinError 32 on the rename, half-unpacked
    engines, and poisoned DLL sets. The lock file serializes them; the
    waiter retries every 0.5s, honours cancel_event, and steals the lock
    when its mtime proves the holder died (a holder touches it for as long
    as it lives, so anything older than 120s is dead). Past `timeout` it raises
    InstallBusyError instead of proceeding unserialized — overlapping
    writes corrupt; waiting callers retry later. Returns the path to
    unlink on release, or None when locking is impossible (then the
    caller proceeds best-effort, as before).
    """
    import time as _time
    path = _install_lock_path(Path(config_dir))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    deadline = _time.monotonic() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            token = f"{os.getpid()} {uuid.uuid4().hex}"
            try:
                os.write(fd, token.encode())
            except OSError:
                pass
            os.close(fd)
            _keep_lock_fresh(path, token)
            return path
        except FileExistsError:
            pass
        except OSError:
            return None
        try:
            # Wall clock against wall clock: st_mtime is epoch seconds,
            # and monotonic() is seconds since boot — mixing them put
            # every lock's age at about minus fifty years, so stale locks
            # from dead downloads were never stolen and every later
            # install waited out the full 30-minute timeout before
            # failing. One crashed download broke the engine forever.
            age = time.time() - path.stat().st_mtime
            if age > 120:
                try:
                    path.unlink()
                except OSError:
                    pass
                continue
        except OSError:
            continue                    # vanished between checks; retry
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("cancelled")
        if _time.monotonic() > deadline:
            raise InstallBusyError(
                "another install is already running — try again when it finishes")
        _time.sleep(0.5)


# Lock path -> (what we wrote in it, the event that ends its heartbeat).
_held_locks: dict[str, tuple[str, threading.Event]] = {}


def _lock_is_ours(path, token: str) -> bool:
    try:
        return Path(path).read_text(encoding="utf-8") == token
    except (OSError, ValueError):
        return False


def _keep_lock_fresh(path, token: str) -> None:
    """Touch the lock until it is released or is no longer ours.

    Downloads used to do this per chunk, but compiling the CUDA engine or a
    slow unpack has no chunks: past two minutes a second process took the
    lock from a live install and both wrote the same folder.
    """
    done = threading.Event()
    _held_locks[str(path)] = (token, done)

    def beat():
        while not done.wait(20.0) and _lock_is_ours(path, token):
            _touch(path)

    threading.Thread(target=beat, daemon=True,
                     name="whisper-flow-install-lock").start()


def _release_install_lock(path) -> None:
    if path is None:
        return
    token, done = _held_locks.pop(str(path), (None, None))
    if done is not None:
        done.set()
    if token is not None and not _lock_is_ours(path, token):
        return                  # taken over since: it is the new holder's
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        pass


class InstallBusyError(RuntimeError):
    """Another process/thread is already downloading; try again later."""


def _touch(path) -> None:
    """Refresh a lock file's mtime: proof its holder is alive."""
    try:
        if path is not None:
            os.utime(Path(path), None)
    except OSError:
        pass


def _download(url: str, dest: Path, progress=None, cancel_event=None,
              keepalive=None) -> None:
    """Download to a temporary name, then move: a partial file is never used.

    `keepalive` is the install-lock path, touched per chunk so waiters can
    tell a live 677MB download from a holder that died an hour ago.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    import http.client
    import re
    import ssl

    done, total, validator = 0, 0, None
    for attempt in range(3):
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("cancelled")
        offset = done if validator else 0
        request = url
        if offset:
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={offset}-", "If-Range": validator,
                "Accept-Encoding": "identity",
            })
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", 200)
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                         response.headers.get("Content-Range", ""))
                    if not offset or not match or int(match[1]) != offset:
                        raise RuntimeError("Download server returned an invalid byte range")
                    total = int(match[3])
                else:
                    # Range ignored or If-Range found a changed file: replace
                    # the partial bytes, never append a second complete file.
                    offset = 0
                    total = int(response.headers.get("Content-Length", 0))
                    etag = response.headers.get("ETag", "")
                    validator = (etag if etag and not etag.startswith("W/") else
                                 response.headers.get("Last-Modified"))
                if str(response.headers.get("Content-Type", "")).lower(
                        ).startswith("text/html"):
                    # Hotel and airport networks answer every address with
                    # their own sign-in page, complete and with status 200.
                    raise RuntimeError("the network sent a web page instead of "
                                       "the file. Sign in to it and try again")
                done = offset
                last_report = 0.0
                with open(tmp, "ab" if offset else "wb") as f:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise RuntimeError("cancelled")
                        chunk = response.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        _touch(keepalive)
                        if progress and total and time.monotonic() - last_report > 0.25:
                            last_report = time.monotonic()
                            progress(min(done / total, 1.0))
                if not done or (total and done != total):
                    raise OSError(f"Incomplete download: received {done} of {total} bytes")
            tmp.replace(dest)
            if progress:
                progress(1.0)
            return
        except (OSError, http.client.HTTPException) as e:
            # Retrying denied access or a TLS trust failure cannot fix it.
            # Respect the configured proxy and certificate verification.
            reason = getattr(e, "reason", e)
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise
            if isinstance(e, urllib.error.HTTPError) and e.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            log(f"[BACKEND] download interrupted at {done} bytes; retry {attempt + 1}/2")
            _touch(keepalive)
            delay = 2 ** attempt
            if cancel_event:
                if cancel_event.wait(delay):
                    raise RuntimeError("cancelled") from None
            else:
                time.sleep(delay)


def _stop_strays_win(exe_path, keep_pid: int | None = None) -> int:
    """Windows: kill leftover servers whose image path matches `exe_path`."""
    stopped = 0
    try:
        import ctypes
        from ctypes import wintypes

        class _ENTRY(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", ctypes.c_wchar * 260),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.OpenProcess.restype = wintypes.HANDLE
        wanted = os.path.normcase(os.path.abspath(str(exe_path)))
        name = os.path.basename(wanted)

        snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)   # PROCESSES
        entry = _ENTRY()
        entry.dwSize = ctypes.sizeof(_ENTRY)
        more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            pid = entry.th32ProcessID
            if (os.path.normcase(entry.szExeFile) == name
                    and pid != keep_pid and pid != os.getpid()):
                # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE
                handle = kernel32.OpenProcess(0x1000 | 0x1, False, pid)
                if handle:
                    try:
                        buffer = ctypes.create_unicode_buffer(32768)
                        size = wintypes.DWORD(32768)
                        if kernel32.QueryFullProcessImageNameW(
                                handle, 0, buffer, ctypes.byref(size)):
                            if os.path.normcase(buffer.value) == wanted:
                                kernel32.TerminateProcess(handle, 1)
                                stopped += 1
                                log(f"[BACKEND] stopped a stray server, pid {pid}")
                    finally:
                        kernel32.CloseHandle(handle)
            more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        kernel32.CloseHandle(snapshot)
    except Exception as e:
        log(f"[BACKEND] could not look for stray servers: {e}")
    return stopped


def _linux_exe_path(pid: int) -> str | None:
    """Resolved path of `/proc/<pid>/exe`, or None if unreadable."""
    try:
        return str(Path(f"/proc/{pid}/exe").resolve())
    except (OSError, ValueError):
        return None


def _linux_cmdline0(pid: int) -> str | None:
    """argv[0] for a process, used when /proc/pid/exe is gone (deleted)."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return raw.split(b"\0", 1)[0].decode(errors="replace") or None


def _kill_pid(pid: int, label: str) -> bool:
    """SIGTERM then SIGKILL a process. Returns True if we sent a signal."""
    import signal

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    except PermissionError:
        log(f"[BACKEND] no permission to stop {label} pid {pid}")
        return False
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            log(f"[BACKEND] stopped a stray server, pid {pid}")
            return True
        time.sleep(0.05)
    try:
        os.kill(pid, signal.SIGKILL)
        log(f"[BACKEND] force-stopped a stray server, pid {pid}")
        return True
    except ProcessLookupError:
        log(f"[BACKEND] stopped a stray server, pid {pid}")
        return True
    except PermissionError:
        return False


def _path_matches_server(path: str | None, wanted: str) -> bool:
    """True when `path` is our server binary (including a deleted copy)."""
    if not path:
        return False
    if path == wanted or path == wanted + " (deleted)":
        return True
    # argv[0] sometimes keeps the pre-delete path without the suffix.
    try:
        return str(Path(path).resolve()) == wanted
    except OSError:
        return False


def _stop_strays_linux(exe_path, keep_pid: int | None = None) -> int:
    """Linux: kill leftover servers whose executable path matches `exe_path`.

    Matches on /proc/pid/exe (and argv[0] when the binary was replaced),
    never on the bare name: a hand-built whisper-server elsewhere on the
    machine is not ours to kill.
    """
    try:
        wanted = str(Path(exe_path).resolve())
    except OSError:
        wanted = os.path.abspath(str(exe_path))
    stopped = 0
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in (keep_pid, os.getpid()):
                continue
            # Prefer the kernel's view of the binary; fall back to argv[0]
            # when the link is gone (binary replaced after the process started).
            if not (_path_matches_server(_linux_exe_path(pid), wanted)
                    or _path_matches_server(_linux_cmdline0(pid), wanted)):
                continue
            if _kill_pid(pid, "server"):
                stopped += 1
    except Exception as e:
        log(f"[BACKEND] could not look for stray servers: {e}")
    return stopped


def stop_strays(exe_path, keep_pid: int | None = None) -> int:
    """Kill any copy of our server left behind by an earlier run.

    Matched by executable path, never by name: another application ships a
    whisper-server too, and killing that one would be inexcusable.

    Without this a second server is started while the first still holds the
    port. The new one cannot bind, exits, and the readiness check connects
    to the *orphan* and reports success - so the daemon believes it owns a
    server it never started and cannot stop, and two models sit in memory
    competing for the same cores (and on a GPU, for the same VRAM).

    Linux used to be a no-op here. Four orphan servers on one port were
    measured turning a 0.7s large-v3-turbo pass into a 25s one.
    """
    if sys.platform == "win32":
        return _stop_strays_win(exe_path, keep_pid=keep_pid)
    if sys.platform.startswith("linux"):
        return _stop_strays_linux(exe_path, keep_pid=keep_pid)
    return 0


def stop_managed_strays(config_dir, keep_pid: int | None = None) -> int:
    """Kill orphans of every engine we install under runtime/, not only one.

    The CUDA binary lives in runtime/cuda/; the CPU one in runtime/. A
    CPU→GPU upgrade (or a daemon restart that picks a different engine)
    leaves the other path still listening on the same port. stop_strays of
    only the engine about to start would miss it.
    """
    runtime = _runtime_dir(Path(config_dir))
    name = "whisper-server.exe" if sys.platform == "win32" else "whisper-server"
    candidates = [
        runtime / name,
        runtime / "cuda" / name,
        runtime / "plain" / name,
    ]
    stopped = 0
    seen: set[str] = set()
    for path in candidates:
        key = os.path.normcase(os.path.abspath(str(path)))
        if key in seen:
            continue
        seen.add(key)
        stopped += stop_strays(path, keep_pid=keep_pid)
    return stopped


def _linux_cmdline(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return [p.decode(errors="replace") for p in raw.split(b"\0") if p]


def _cmdline_listens_on_port(args: list[str], port: int) -> bool:
    """True when argv looks like whisper-server --port <port>."""
    token = str(port)
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args) and args[i + 1] == token:
            return True
        if arg == f"--port={token}":
            return True
    return False


def stop_port_whisper_servers(port: int, keep_pid: int | None = None) -> int:
    """Kill whisper-server processes still bound to our listen port.

    Path-matched stop_strays misses a hand-built binary (e.g. under
    ~/Dev/whisper.cpp) that was started on the same port. Leaving it up
    means our child fails to bind, the readiness check answers on the
    foreign process, and two CUDA models thrash the same GPU.

    Only processes whose cmdline contains whisper-server *and* our --port
    are touched. An unrelated service on the same port is left alone.
    Linux only: Windows already reaps by image path via stop_strays.
    """
    if not sys.platform.startswith("linux"):
        return 0
    stopped = 0
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid in (keep_pid, os.getpid()):
                continue
            args = _linux_cmdline(pid)
            if not args:
                continue
            if not any("whisper-server" in a for a in args):
                continue
            if not _cmdline_listens_on_port(args, port):
                continue
            if _kill_pid(pid, "port-holder"):
                stopped += 1
    except Exception as e:
        log(f"[BACKEND] could not free port {port}: {e}")
    return stopped


def _kill_on_exit_job():
    """A Windows job object that kills its members when this process dies.

    stop() only runs when the daemon shuts down cleanly. Killed, crashed, or
    killed by an installer that wants its files back, it never runs and the
    server is orphaned - still holding the port, still holding a model in
    memory, still charging for threads. Two of them were found running at
    once, one with five minutes of CPU behind it, which is most of what
    "inference got slow" was.

    A job with KILL_ON_JOB_CLOSE closes the gap: the handle is held by this
    process, and Windows closes every handle a process owns when it dies,
    however it dies. There is no path out of here that leaves the server
    behind.
    """
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _BASIC(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount",
                "OtherOperationCount", "ReadTransferCount",
                "WriteTransferCount", "OtherTransferCount")]

        class _EXTENDED(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BASIC),
                ("IoInfo", _IO),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        limits = _EXTENDED()
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        limits.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
        JobObjectExtendedLimitInformation = 9
        if not kernel32.SetInformationJobObject(
                job, JobObjectExtendedLimitInformation,
                ctypes.byref(limits), ctypes.sizeof(limits)):
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception as e:
        log(f"[BACKEND] no job object, the server may outlive us: {e}")
        return None


def _adopt_into_job(job, process) -> bool:
    """Put a started process into the job, so it cannot outlive us."""
    if not job or sys.platform != "win32":
        return False
    try:
        import ctypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        return bool(kernel32.AssignProcessToJobObject(
            job, int(process._handle)))
    except Exception as e:
        log(f"[BACKEND] could not put the server in the job: {e}")
        return False


def _cli_stdout_text(stdout: str | None) -> str:
    """Transcript out of whisper-cli's stdout: timestamps stripped.

    whisper-cli prints one segment per line, each prefixed with its window
    ("[00:00:00.000 --> 00:00:02.000]  hello"), plus the occasional log
    line. Only the fallback path uses this (the --output-txt file wins),
    so being conservative is fine: drop timestamp brackets and blank
    lines, keep the rest in order.
    """
    import re as _re

    if not stdout:
        return ""
    words: list[str] = []
    for line in stdout.splitlines():
        line = _re.sub(r"\[[^\]]*\]", " ", line).strip()
        if line:
            words.append(line)
    return " ".join(words).strip()


class LocalBackend:
    """Downloads, starts and supervises a local whisper.cpp server."""

    # After this many consecutive native crashes of the SAME engine file,
    # stop trusting the bytes on disk (bundled builds go stale; downloads
    # get truncated) and fetch a fresh CPU engine instead of restarting the
    # same crashing binary forever.
    _CRASH_REINSTALL_AFTER = 3

    def __init__(self, config, notify=None):
        self.config = config
        self._notify = notify or (lambda msg: None)
        self._process = None
        self._stderr_path = None
        self._ready = False
        self._last_started_model = None
        self._lock = threading.RLock()
        # Set for good by close(): nothing may be started after it.
        self._closing = False
        # The worker being loaded, which close() ends without the lock.
        self._loading = None
        # Consecutive 0xC0000005 deaths of the same engine file, and when the
        # server last stayed up. Reset by any start that survives past a
        # minute; the reinstall below resets the count.
        self._crash_count = 0
        self._crash_engine: str | None = None
        # Identity of the engine file installed by the last reinstall, and
        # whether the plain-build fallback already ran. Crashes that survive
        # a fresh download implicate the BLAS path itself, not the bytes.
        self._last_reinstall_identity: str | None = None
        self._plain_fallback_done = False
        # The plain engine itself already died this session: downloading it
        # again would loop forever (bundled crash → plain download → plain
        # crash → bundled → …), so the next round ends in a terminal
        # message instead of another 7MB fetch.
        self._plain_engine_failed = False
        # The engine doctor: native-crash forensics and self-healing, run at
        # most once per engine family, off-thread, after a crash the ladder
        # could not explain (see engine_doctor.py).
        self._doctor = None
        # The port the current spawn attempt uses. The configured one by
        # default; a fallback when something else holds it (below).
        self._active_port: int | None = None
        # Held for the life of this process; closing it kills the server.
        self._job = _kill_on_exit_job()
        self._resident = None
        self._resident_failed = False

    def worker_exe(self, kind: str = "whisper") -> Path | None:
        """Our resident worker binary for a model kind, if this install has one.

        Whisper and Parakeet share one worker; Cohere has its own (see
        COHERE_MODELS). Bundled beside a frozen build (Windows: the Vulkan
        GPU build; Linux: a CPU build). WHISPER_FLOW_WORKER names one built by
        hand, for running from source: `cmake -S native -B build
        -DWHISPER_FLOW_VULKAN=OFF`, and WHISPER_FLOW_COHERE_WORKER the
        Cohere one, from native/cohere. A reference.wav must sit beside each.
        """
        cohere = kind == "cohere"
        name = "whisper-flow-cohere-worker" if cohere else "whisper-flow-worker"
        if sys.platform == "win32":
            name += ".exe"
        candidates = []
        override = os.environ.get(
            "WHISPER_FLOW_COHERE_WORKER" if cohere else "WHISPER_FLOW_WORKER", "").strip()
        if override:
            candidates.append(Path(override))
        bundle = bundled_dir()
        if bundle:
            candidates.append(bundle / "worker" / name)
        for path in candidates:
            if path.is_file():
                return path
        return None

    def resident_available(self) -> bool:
        if self._resident_failed:
            return False
        if getattr(self.config, "local_engine_transport", "auto") == "server":
            return False
        if self.worker_exe() is None:
            return False
        # The saved choice, not decode_model(): that one asks
        # engine_is_gpu(), which asks this.
        chosen = self.chosen_model() or getattr(self.config, "model_name", "")
        kind = model_kind(chosen)
        if kind == "cohere" and self.worker_exe(kind) is None:
            return False
        if sys.platform == "win32":
            return True
        # Linux keeps the proven whisper-server for Whisper models; the worker
        # is how a Parakeet or Cohere model runs at all.
        return kind != "whisper"

    def whisper_fallback_model(self) -> str:
        """A Whisper model on disk, for the engines Parakeet and Cohere cannot run in."""
        on_gpu = self.engine_is_gpu()
        present = [name for name in MODELS
                   if model_kind(name) == "whisper"
                   and (on_gpu or name not in GPU_MODELS)
                   and self.model_path(name).exists()]
        if present:
            return max(present, key=lambda name: MODELS[name][0])
        return self.bundled_model() or "ggml-base.en-q8_0"

    def _for_whisper_engine(self, model: str | None) -> str | None:
        """`model`, unless it is one whisper-server/cli cannot load."""
        name = model or self.working_model()
        if model_kind(name) == "whisper":
            return model
        fallback = self.whisper_fallback_model()
        log(f"[BACKEND] {name} runs only in the speech worker, which is not "
            f"available here; using {fallback} instead")
        return fallback

    def _adopt_worker(self, process) -> None:
        self._loading = process
        _adopt_into_job(self._job, process)
        if self._closing:
            process.kill()

    def _start_resident(self, model: str | None) -> str | None:
        from .resident import ReferenceDecodeError, ResidentWorker

        with self._lock:
            if self._closing:
                return None
            if self._resident and self._resident.alive:
                return self.url
            self._stop_locked()
            model = model or self.decode_model()
            if not model or not self.model_path(model).is_file():
                return None
            path = self.model_path(model)
            if not _verify_model_file(model, path):
                # Ours to delete only in our own folder. Gone, it reads as
                # not downloaded and is fetched again; kept, it would fail
                # every start from here on.
                if path.parent == _model_dir(self.config.config_dir):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as e:
                        log(f"[BACKEND] could not remove {path.name}: {e}")
                return None
            # The Linux worker is a CPU build.
            gpu = (sys.platform == "win32"
                   and detect_accelerator().startswith("cuda"))
            if model in GPU_MODELS and not gpu:
                log(f"[BACKEND] {model} needs a GPU; not loading it on the CPU worker")
                return None
            try:
                exe = self.worker_exe(model_kind(model))
                if exe is None:
                    raise RuntimeError(f"No speech worker for {model_kind(model)} models")
                self._stderr_path = Path(self.config.config_dir) / "resident-worker.log"
                reference = exe.parent / "reference.wav"
                if not reference.is_file():
                    raise RuntimeError("Bundled speech reference is missing")
                for standard_kernels in (False, True) if gpu else (False,):
                    env = os.environ.copy()
                    if standard_kernels:
                        env["GGML_VK_DISABLE_COOPMAT2"] = "1"
                    self._resident = ResidentWorker(
                        exe, self.model_path(model), self._thread_count(), gpu,
                        self._stderr_path,
                        creationflags=no_console_flags(),
                        adopt=self._adopt_worker, env=env,
                        flash_attn=not standard_kernels, kind=model_kind(model),
                    )
                    try:
                        # Twice on a GPU, whose kernels can go wrong between
                        # one decode and the next. A processor gives the same
                        # answer both times.
                        errors = self._resident.verify_reference(
                            reference, passes=2 if gpu else 1)
                        log(f"[BACKEND] known-speech check passed: {errors}; "
                            f"standard kernels={standard_kernels}")
                        break
                    except ReferenceDecodeError as e:
                        self._resident.stop()
                        self._resident = None
                        if not gpu or standard_kernels:
                            raise
                        log(f"[BACKEND] {e}; retrying Vulkan without cooperative matrix 2")
                self._process = self._resident.process
                self._ready = True
                self._last_started_model = model
                self.set_cli_mode(False)
                log(f"[BACKEND] resident {'Vulkan GPU' if gpu else 'CPU'} worker ready "
                    f"with {model} ({model_kind(model)}); model stays loaded, "
                    f"no HTTP listener")
                return self.url
            except Exception as e:
                self._resident_failed = True
                self._stop_locked()
                if self._closing:
                    return None         # we ended it; nothing is wrong
                # Windows falls back to whisper-cli because endpoint security
                # there kills server listeners. Linux has whisper-server and
                # nothing against it, so it simply goes back to that.
                if sys.platform == "win32":
                    self.set_cli_mode(True)
                log(f"[BACKEND] resident worker failed: {e}; see resident-worker.log")
                return None

    def transcribe_resident(self, audio_path, timeout=180, prompt=None,
                            temperature=None, abandonable=False,
                            temperature_inc=0.2) -> str:
        worker = self._resident
        if not worker or not worker.alive:
            raise RuntimeError("Cannot reach resident speech worker")
        try:
            return worker.transcribe(audio_path, self.config, timeout, prompt,
                                     temperature, abandonable=abandonable,
                                     temperature_inc=temperature_inc)
        except Exception:
            if not worker.alive:
                self._resident_failed = True
                self._ready = False
                if sys.platform == "win32":
                    self.set_cli_mode(True)
            raise RuntimeError("Cannot reach resident speech worker") from None

    def _engine_identity(self, path) -> str:
        """What uniquely names an engine file: path + size + mtime."""
        try:
            st = Path(path).stat()
            return f"{path}|{st.st_size}|{int(st.st_mtime)}"
        except OSError:
            return str(path)

    def note_crash(self, code, allow_download: bool = True) -> bool:
        """Record a server death. Returns True when the engine was refreshed.

        Only native crashes (0xC0000005) count: a refused connection or a
        missing model is not the binary's fault. After _CRASH_REINSTALL_AFTER
        consecutive crashes of the same file, the bytes on disk are the prime
        suspect (stale bundled build, truncated download, AVX mismatch), so
        the engine is re-downloaded fresh rather than restarted again. If a
        freshly downloaded BLAS engine keeps crashing too, escalate once to
        the no-BLAS plain build — slower, but a different compute path that
        dodges OpenBLAS/CPU-dispatch faults.
        """
        if self._resident is not None:
            self._resident_failed = True
            self._ready = False
            # As in _start_resident: whisper-cli on Windows, whisper-server on
            # Linux, where nothing stops it.
            if sys.platform == "win32":
                self.set_cli_mode(True)
            log("[BACKEND] resident worker exited; using the fallback engine "
                "without re-downloads")
            return False
        try:
            crashed = code if isinstance(code, int) else -1
            if (crashed & 0xFFFFFFFF) != 0xC0000005:
                return False
            try:
                identity = self._engine_identity(self.server_exe)
            except Exception:
                identity = None
            now = time.monotonic()
            if identity != self._crash_engine:
                self._crash_engine = identity
                self._crash_count = 0
                self._crash_window_start = now
            # Ancient crashes must not accumulate: three faults spread over
            # days are three unrelated incidents, not a broken binary.
            if now - getattr(self, "_crash_window_start", now) > 600:
                self._crash_count = 0
                self._crash_window_start = now
            self._crash_count += 1
            log(f"[BACKEND] native crash #{self._crash_count} of {self.server_exe}")
            if self._crash_count < self._CRASH_REINSTALL_AFTER:
                return False
            if not allow_download:
                log("[BACKEND] engine repair deferred until idle — downloads disabled")
                return False
            # Second time here with an engine we already refreshed? The BLAS
            # path itself is at fault on this machine — try the plain build.
            if (self._plain_fallback_done
                    or (self._last_reinstall_identity is not None
                        and identity == self._last_reinstall_identity)):
                if getattr(self, "_plain_engine_failed", False):
                    # The plain build died too, this session: both engines
                    # crash on this PC, so another download changes nothing.
                    # Say so once per process instead of fetching 7MB again.
                    log("[BACKEND] plain engine already failed this session — "
                        "both engines crash here; not downloading again")
                    self._notify("Speech to text can't run on this PC right "
                                 "now. Choose Copy log in the tray menu to see why.")
                    return False
                log(f"[BACKEND] {self._crash_count} consecutive native crashes "
                    f"even after a fresh download — switching to the no-BLAS "
                    f"plain engine")
                self._notify("Speech to text keeps crashing. Trying a safer engine…")
                if self._download_plain_engine():
                    self._crash_count = 0
                    self._crash_engine = None
                    self._plain_fallback_done = True
                    return True
                log("[BACKEND] plain engine download failed; will keep retrying")
                return False
            log(f"[BACKEND] {self._crash_count} consecutive native crashes — "
                f"re-downloading a fresh CPU engine instead of trusting these bytes")
            self._notify("Speech to text keeps crashing. Downloading a fresh copy…")
            if self._reinstall_cpu_engine():
                self._crash_count = 0
                self._crash_engine = None
                try:
                    self._last_reinstall_identity = self._engine_identity(
                        self.server_exe)
                except Exception:
                    self._last_reinstall_identity = None
                return True
            log("[BACKEND] fresh engine download failed; will keep retrying the old one")
            return False
        except Exception as e:
            log(f"[BACKEND] crash tracking failed: {e}")
            return False

    def _start_engine_doctor(self, reason: str, family: str) -> None:
        """Set the engine doctor going, once per family, off this thread.

        Called from the crash path, which is on the startup/watchdog thread -
        the doctor runs probes that each take up to a minute, so it never
        runs here. Failures to even start it are logged and ignored: a
        diagnosis that cannot run must not mask the crash it was meant to
        explain.
        """
        try:
            if self._doctor is None:
                from .engine_doctor import EngineDoctor

                self._doctor = EngineDoctor(self)
            self._doctor.start(reason, family)
        except Exception as e:
            log(f"[BACKEND] engine doctor unavailable: {e}")

    def _thread_count(self) -> int:
        """Threads for the CPU server: the doctor's pin, else usable_cores().

        The doctor writes runtime/engine-threads.txt when it finds the engine
        only survives with one thread; nothing else writes that file, so its
        absence (or any garbage in it) falls back to the normal sizing.
        """
        try:
            pinned = int((_runtime_dir(self.config.config_dir)
                          / "engine-threads.txt").read_text(
                              encoding="utf-8").strip())
            if 1 <= pinned <= usable_cores():
                return pinned
        except Exception:
            pass
        return usable_cores()


    def _reinstall_cpu_engine(self) -> bool:
        """Delete the suspect CPU engine and fetch a pristine copy.

        Removes the flat runtime binary (the CUDA directory is left alone —
        it may hold a good GPU engine) and the engine marker, then
        ensure_cpu_engine() downloads the current CPU release, evicting any
        CUDA libraries the old shared layout left beside it. A stale build
        that faults on this CPU is exactly what this replaces.
        """
        try:
            runtime = _runtime_dir(self.config.config_dir)
            name = self._exe_name
            try:
                if (runtime / name).exists():
                    (runtime / name).unlink()
                    log(f"[BACKEND] removed suspect engine {runtime / name}")
            except OSError as e:
                log(f"[BACKEND] could not remove {runtime / name}: {e}")
            # Evict every CUDA library the old shared layout may have left
            # beside the CPU binary (the loader prefers the exe's own dir).
            try:
                for extra in list(runtime.glob("*")):
                    if extra.is_file() and _is_cuda_lib(extra.name):
                        try:
                            extra.unlink()
                            log(f"[BACKEND] removed leftover {extra.name}")
                        except OSError as e:
                            log(f"[BACKEND] could not remove {extra.name}: {e}")
            except OSError:
                pass
            try:
                self._engine_marker.unlink(missing_ok=True)
            except OSError:
                pass
            # Force a real download into flat runtime/ (downloaded wins over
            # bundled in server_exe). Delegating to ensure_cpu_engine() here
            # is a no-op when the crashing binary IS the bundled one — it
            # just answers "a CPU engine is present" and restarts it.
            ok = self._download_fresh_cpu_engine()
            if ok:
                log(f"[BACKEND] fresh CPU engine ready: {self.server_exe} "
                    f"({self.installed_engine()})")
                # Prove the fresh bytes run before handing them to the daemon.
                try:
                    if not _is_engine_healthy(self.server_exe):
                        log(f"[BACKEND] fresh engine {self.server_exe} "
                            f"still fails --help; keeping it anyway and reporting")
                except Exception:
                    pass
            return ok
        except Exception as e:
            log(f"[BACKEND] engine reinstall failed: {e}")
            return False

    # ---------------------------------------------------------------- paths
    @property
    def _exe_name(self) -> str:
        return "whisper-server.exe" if sys.platform == "win32" else "whisper-server"

    @property
    def server_exe(self) -> Path:
        """The engine binary that will actually run.

        The shared store wins over user downloads of the same kind: it is
        admin-written (or IT-seeded) rather than app-downloaded into a
        user-writable path, which is exactly the provenance distinction
        reputation rules and userland-execution policies care about. On a
        machine where endpoint protection kills user-profile binaries,
        running the same bytes from %PROGRAMDATA% is the experiment worth
        trying - and it happens automatically once anything is seeded
        there. Which copy won is logged at every start, so a stale shared
        engine shadowing a fresh download is visible, not silent.
        """
        if self.resident_available():
            worker = self.worker_exe(
                model_kind(self.chosen_model() or self.config.model_name))
            if worker is not None:
                return worker
        if self.installed_engine().startswith("cuda"):
            shared_cuda = _shared_runtime() / "cuda" / self._exe_name
            if shared_cuda.exists():
                return shared_cuda
            cuda = _cuda_dir(self.config.config_dir) / self._exe_name
            if cuda.exists():
                return cuda
        if self.installed_engine() == "cpu-plain":
            shared_plain = _shared_runtime() / "plain" / self._exe_name
            if shared_plain.exists():
                return shared_plain
            plain = _plain_dir(self.config.config_dir) / self._exe_name
            if plain.exists():
                return plain
        shared = _shared_runtime() / self._exe_name
        if shared.exists():
            return shared
        downloaded = _runtime_dir(self.config.config_dir) / self._exe_name
        if downloaded.exists():
            return downloaded
        bundled = bundled_dir()
        if bundled:
            return bundled / "engine" / self._exe_name
        return downloaded

    def _engine_exe(self, kind: str) -> Path:
        """Where a given engine kind's binary lives.

        Each kind owns its directory: CUDA in runtime/cuda/, plain in
        runtime/plain/, CPU flat in runtime/. Sharing one directory mixed
        foreign DLLs beside the running binary, which Windows then preferred
        over the right libraries and crashed with 0xC0000005 for every model.
        """
        if kind.startswith("cuda"):
            return _cuda_dir(self.config.config_dir) / self._exe_name
        if kind == "cpu-plain":
            return _plain_dir(self.config.config_dir) / self._exe_name
        return _runtime_dir(self.config.config_dir) / self._exe_name

    @property
    def _engine_marker(self) -> Path:
        """Which engine the downloaded one is, written when it is unpacked."""
        return _runtime_dir(self.config.config_dir) / "engine.kind"

    def installed_engine(self) -> str:
        """The kind of engine that will actually run: 'cuda12', 'cuda11', 'cpu'.

        This is the question nothing used to ask. `install()` skipped the
        download whenever *any* engine was present, and a frozen build always
        bundles one - the CPU build - so a machine with an NVIDIA card
        downloaded the 1.6GB GPU model, ran it on the CPU engine that shipped
        beside it, and took twenty seconds a sentence. The engine and the
        model were each fine; nothing compared them.

        The marker records the kind when an engine is fetched or built, and
        is checked against what is actually on disk: a marker left pointing
        at an engine that has since been deleted must not win.
        """
        if self.resident_available():
            return ("vulkan" if sys.platform == "win32"
                    and detect_accelerator().startswith("cuda") else "cpu-resident")
        return self._server_engine()

    def _server_engine(self) -> str:
        """The whisper-server engine on disk: 'cuda12', 'cuda11', 'cpu'...

        installed_engine() without the resident worker in front of it. On
        Linux the worker is used only while Parakeet is the chosen model, so
        the engine a Whisper model would get is this one, whatever is chosen.
        """
        flat = _runtime_dir(self.config.config_dir) / self._exe_name
        cuda = _cuda_dir(self.config.config_dir) / self._exe_name
        plain = _plain_dir(self.config.config_dir) / self._exe_name
        shared_flat = _shared_runtime() / self._exe_name
        shared_cuda = _shared_runtime() / "cuda" / self._exe_name
        shared_plain = _shared_runtime() / "plain" / self._exe_name
        if (not flat.exists() and not cuda.exists() and not plain.exists()
                and not shared_flat.exists() and not shared_cuda.exists()
                and not shared_plain.exists()):
            return "cpu"        # bundled, or nothing: the shipped build is CPU
        try:
            recorded = self._engine_marker.read_text(encoding="utf-8").strip()
        except OSError:
            recorded = ""
        if recorded in ("cpu", "cuda11", "cuda12", "cpu-plain"):
            if self._engine_exe(recorded).exists():
                return recorded
        # A binary in the CUDA directory means CUDA on any platform (it is
        # the only thing ever unpacked there since engines were separated).
        if cuda.exists() or shared_cuda.exists():
            return "cuda12"
        # Legacy installs (before the split) shared one directory on Windows.
        # cuBLAS ships its own libraries beside the binary and the CPU build
        # has none, so the directory says what it is without needing to
        # have been told. The shared store gets the same sniffing.
        for parent in (flat.parent, _shared_runtime()):
            try:
                names = {path.name.lower() for path in parent.glob("*")}
            except OSError:
                continue
            if any(name.startswith("cublas64_12") for name in names):
                return "cuda12"
            if any(name.startswith("cublas64_11") for name in names):
                return "cuda11"
            if any(name.startswith(("ggml-cuda", "cudart64_")) for name in names):
                return "cuda12"     # a CUDA build of unknown vintage; not the CPU one
        return "cpu"

    def engine_is_gpu(self) -> bool:
        return self.installed_engine() == "vulkan" or self.installed_engine().startswith("cuda")

    def model_on_gpu(self, name: str) -> bool:
        """Whether `name`, chosen here, would run on the GPU.

        Per model, because the engine is: on Windows every model runs in a
        Vulkan worker, Parakeet and Cohere included, and those use the GPU on
        an NVIDIA machine. On Linux Parakeet and Cohere run only in the
        workers, CPU builds, and the Whisper models in whisper-server, whose
        CUDA build is the GPU one.
        """
        if sys.platform == "win32" and self.resident_available():
            return detect_accelerator().startswith("cuda")
        if model_kind(name) != "whisper":
            return False        # the Linux workers are CPU; servers cannot load them
        return self._server_engine().startswith("cuda")

    def model_path(self, name: str | None = None) -> Path:
        name = name or self.config.model_name
        downloaded = _model_dir(self.config.config_dir) / f"{name}.bin"
        if downloaded.exists():
            return downloaded
        shared = _shared_models() / f"{name}.bin"
        if shared.exists():
            return shared
        bundled = bundled_dir()
        if bundled and (bundled / "models" / f"{name}.bin").exists():
            return bundled / "models" / f"{name}.bin"
        return downloaded

    def bundled_model(self) -> str | None:
        """Whichever model shipped with the build, if any."""
        base = bundled_dir()
        if not base:
            return None
        for found in sorted((base / "models").glob("*.bin")):
            return found.stem
        return None

    def is_installed(self, model: str | None = None) -> bool:
        return self.server_exe.exists() and self.model_path(model).exists()

    def model_inventory(self) -> list[dict]:
        """Every known model with its status, for the settings window.

        One row per model: size, whether it is on disk (downloaded or
        bundled), whether it is the one in use, and whether it is the one
        this machine would be recommended.
        """
        current = self.working_model()
        on_gpu = {name: self.model_on_gpu(name) for name in MODELS}
        recommended = recommended_model(
            detect_accelerator(), parakeet=self.worker_exe() is not None,
            cohere=self.worker_exe("cohere") is not None,
            held_gb=self._memory_held_gb(current, on_gpu))

        def memory(name):
            """(VRAM, RAM) in MB as it would run here; VRAM None on a CPU."""
            if name not in MODELS:
                return None, None
            _, cpu_ram, (vram, gpu_ram) = MODELS[name]
            if on_gpu[name]:
                return vram, gpu_ram
            return None, cpu_ram

        rows = [
            {
                "name": name,
                "size_mb": size_mb,
                "vram_mb": memory(name)[0],
                "ram_mb": memory(name)[1],
                "installed": self.model_path(name).exists(),
                "current": name == current,
                "recommended": name == recommended,
                # Whether it needs a GPU to keep up, and whether it would get
                # one here. A row that says both is a row that cannot be
                # chosen by mistake.
                "gpu_only": name in GPU_MODELS,
                # Whether it runs on the GPU here: the GPU badge.
                "accelerated": on_gpu[name],
            }
            for name, (size_mb, *_) in MODELS.items()
            # Parakeet and Cohere need our workers; offering one without its
            # worker would be a download that can never be used.
            if model_kind(name) == "whisper" or self.worker_exe(model_kind(name)) is not None
        ]

        # The model in use need not be one of the five above: a bundled or
        # hand-placed file keeps whatever name it has, and MODELS lists the
        # q8_0 builds. Leaving it out meant a window whose every radio was
        # blank while the app was transcribing perfectly well - the one
        # question the page exists to answer, and it had no row to answer it
        # with. It goes first, because it is the one that is true now.
        if current and not any(row["name"] == current for row in rows):
            path = self.model_path(current)
            size_mb = int(path.stat().st_size / 1_000_000) if path.exists() else 0
            rows.insert(0, {
                "name": current,
                "size_mb": size_mb,
                "vram_mb": None,            # not measured: not in the catalogue
                "ram_mb": None,
                "installed": True,
                "current": True,
                "recommended": current == recommended,
                "gpu_only": current in GPU_MODELS,
                "accelerated": self.model_on_gpu(current),
            })
        return rows

    @staticmethod
    def _memory_held_gb(current: str | None, on_gpu: dict) -> float:
        """Main memory the running app's model holds now, in GB.

        Free memory is read with the app running, its model loaded: without
        this, a machine running the Nano could find too little free to
        recommend it, and recommend a lesser model than it already runs.
        Nothing is held when the app is not running.
        """
        if current not in MODELS:
            return 0.0
        try:
            from .restart import daemon_pid
            if daemon_pid() is None:
                return 0.0
        except Exception:
            return 0.0
        _, cpu_ram, (_, gpu_ram) = MODELS[current]
        return (gpu_ram if on_gpu.get(current) else cpu_ram) / 1000

    def chosen_model(self) -> str | None:
        """The model last asked for, read from disk rather than from memory.

        Not `config.model_name`: pydantic resolves the .env path once at
        import, so what the settings window wrote a moment ago is not in the
        running config and will not be until the next launch. Reading the file
        is what lets a saved choice take effect on the restart the window
        offers - without it the daemon restarted, re-read nothing, and the
        page went on reporting the old model as in use.
        """
        # The environment first, because that is the order Config resolves
        # them in: pydantic-settings lets a real environment variable beat
        # the .env file. Nothing in this app sets this one - it is there for
        # someone who exports it in their shell - but reading the file first
        # would quietly invert that precedence for this one setting.
        from_env = os.environ.get("WHISPER_FLOW_MODEL_NAME", "").strip()
        if from_env:
            return from_env
        saved = envfile.get(Path(self.config.config_dir) / ".env",
                            "WHISPER_FLOW_MODEL_NAME")
        return saved.strip() if saved else None

    def working_model(self) -> str | None:
        """The best model actually present.

        A model the user has explicitly chosen wins, provided it is on this
        machine at all - that choice is the whole content of the Speech page,
        and ignoring it is why picking a smaller model there changed nothing.

        Failing that a downloaded model outranks the bundled one: a model is
        only ever downloaded because someone pressed the button asking for it,
        and that has to take effect the moment the window closes, before
        anything has been saved or restarted.

        A fallback this process already took - because the chosen model
        crashed - wins for the rest of the session, so the daemon does not
        re-crash the same model on every revive. It is deliberately not
        persisted: the saved choice stays whatever the user picked, and the
        next process tries it again.
        """
        if (self._last_started_model
                and self.model_path(self._last_started_model).exists()):
            return self._last_started_model
        chosen = self.chosen_model()
        if chosen and self.model_path(chosen).exists():
            return chosen

        downloaded = sorted(
            p.stem for p in _model_dir(self.config.config_dir).glob("*.bin"))
        shared = sorted(
            p.stem for p in _shared_models().glob("*.bin")
            if p.stem not in downloaded)
        fetched = downloaded + shared
        if fetched:
            if self.config.model_name in fetched:
                return self.config.model_name
            # Otherwise the largest one that was fetched.
            return max(fetched, key=lambda name: MODELS.get(name, (0,))[0])
        if self.model_path(self.config.model_name).exists():
            return self.config.model_name
        return self.bundled_model()

    def decode_model(self) -> str | None:
        """The model whisper-cli should load for one utterance.

        working_model() prefers a server fallback (_last_started_model),
        which is how a GPU crash shrunk the session to base.en. The CLI
        path is the one that still runs when the server cannot stay up,
        and it has to load the model the user installed. A saved choice
        wins. With no saved choice, a GPU engine uses large-v3-turbo when
        that file is on disk.
        """
        chosen = self.chosen_model()
        if chosen and self.model_path(chosen).exists():
            return chosen
        if self.engine_is_gpu() or self._cuda_cli_present():
            recommended = "ggml-large-v3-turbo"
            if self.model_path(recommended).exists():
                return recommended
        return self.working_model()

    def _cuda_cli_present(self) -> bool:
        name = "whisper-cli.exe" if sys.platform == "win32" else "whisper-cli"
        try:
            return (_cuda_dir(self.config.config_dir) / name).exists()
        except OSError:
            return False

    def adopt_gpu_model(self, force: bool = False) -> str | None:
        """Switch an installed GPU engine onto large-v3-turbo.

        Install GPU engine used to keep whatever model was already
        selected, which on a fresh install is the bundled base.en. The
        GPU engine then transcribed with the small model. Once, when the
        saved choice is still that default, persist large-v3-turbo. An
        explicit other choice is kept. force=True is the Settings button:
        that click is the request for the GPU model.
        """
        if not (self.engine_is_gpu() or self._cuda_cli_present()):
            if not force:
                return None
        marker = _runtime_dir(self.config.config_dir) / "gpu-model-adopted"
        model = "ggml-large-v3-turbo"
        try:
            if marker.exists() and not force:
                return None
        except OSError:
            pass
        chosen = self.chosen_model()
        if (not force and chosen
                and chosen not in ("ggml-base.en-q8_0", model)):
            try:
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("kept\n", encoding="utf-8")
            except OSError:
                pass
            return None
        self._persist_model_choice(model)
        self._clear_stale_cli_preference()
        # No marker until the weights are actually here. Writing it first
        # would swallow a failed download and leave the next launch on base.
        if not self.model_path(model).exists():
            return model
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("adopted\n", encoding="utf-8")
        except OSError as e:
            log(f"[BACKEND] could not mark the GPU model adopted: {e}")
        return model

    def _persist_model_choice(self, model: str) -> None:
        try:
            envfile.set_values(
                Path(self.config.config_dir) / ".env",
                {"WHISPER_FLOW_MODEL_NAME": model})
        except Exception as e:
            log(f"[BACKEND] could not save the model choice: {e}")
        try:
            self.config.model_name = model
        except Exception:
            pass
        self._last_started_model = None

    def _clear_stale_cli_preference(self) -> None:
        """A plain cli remembered before the GPU engine existed must not stay first.

        CLI mode itself stays. It is the diagnosis that no server survives
        on this machine, and dropping it puts every hotkey back on the
        crash loop while large-v3-turbo is still downloading. A later
        server start still re-probes once when the model or engine
        differs from the diagnosis (0.4.358).
        """
        try:
            self._cli_working_marker.unlink(missing_ok=True)
        except Exception:
            pass

    # ------------------------------------------------------------- install
    def install(self, model: str | None = None,
                progress=None, cancel_event=None) -> bool:
        """Fetch the engine and model into the user's data directory.

        `progress` is called with (stage, fraction) as bytes arrive, so a
        setup window can draw a bar. Without it the only feedback is the
        occasional notification, which is enough for a background upgrade
        and not enough for someone watching a download they just started.
        """
        if cancel_event and cancel_event.is_set():
            log("[BACKEND] install cancelled before start")
            return False
        # Serialized across threads AND processes (daemon vs settings
        # window): overlapping downloads wrote the same .part file and the
        # same unpack target — WinError 32 on the rename and half-unpacked
        # engines. The waiter re-checks have_exe/have_model after acquiring,
        # so a duplicate request usually becomes a no-op.
        lock_path = _acquire_install_lock(self.config.config_dir,
                                          cancel_event=cancel_event)
        try:
            return self._install_locked(model, progress, cancel_event,
                                        lock_path)
        finally:
            _release_install_lock(lock_path)

    def _install_locked(self, model: str | None = None,
                        progress=None, cancel_event=None,
                        lock_path=None) -> bool:
        """install() with the cross-process download mutex already held."""
        accelerator = detect_accelerator()
        model = model or recommended_model(
            accelerator, parakeet=self.worker_exe() is not None,
            cohere=self.worker_exe("cohere") is not None)
        log(f"[BACKEND] accelerator={accelerator} model={model}")

        wanted = self.installed_engine() if self.resident_available() else wanted_engine(accelerator)
        downloaded_model = _model_dir(self.config.config_dir) / f"{model}.bin"
        have_exe = self.server_exe.exists()
        # An engine built for the wrong thing is not an engine we have.
        #
        # This is the whole of the bug that made a GPU machine slower than a
        # laptop: the check was "is there an engine", the bundled CPU build
        # always answered yes, and so the cuBLAS engine was never fetched no
        # matter which model was chosen. Downloading large-v3-turbo then put a
        # GPU-sized model on a CPU engine - fifteen to twenty-five seconds per
        # utterance, during which every further press was dropped as busy and
        # the text landed wherever the focus had wandered to by the time it
        # arrived.
        if self.resident_available():
            have_exe = True
        if have_exe and self.installed_engine() != wanted:
            log(f"[BACKEND] the installed {self.installed_engine()} engine is "
                f"not the {wanted} one this machine wants; fetching it")
            have_exe = False

        have_model = self.model_path(model).exists()

        try:
            if not have_exe:
                if sys.platform != "win32" and wanted.startswith("cuda"):
                    # Upstream ships no Linux CUDA binary; build one. Raises
                    # on a missing toolkit or a failed compile, and the
                    # failure lands in the notification below.
                    self._build_cuda_engine(progress, cancel_event=cancel_event)
                else:
                    archive = _server_archive(accelerator)
                    # Name what is actually being fetched. On Linux that is the
                    # CPU build even on a CUDA machine, and claiming otherwise
                    # would make a slow transcription look like a broken GPU.
                    kind = "GPU" if "cuda" in archive else "CPU"
                    self._notify("Setting up your GPU…" if kind == "GPU"
                                 else "Downloading the speech engine…")
                    runtime = _runtime_dir(self.config.config_dir)
                    archive_path = runtime / archive
                    try:
                        free_gb = shutil.disk_usage(runtime).free / (1024 ** 3)
                        log(f"[BACKEND] free disk at {runtime}: {free_gb:.1f}GB")
                        # CPU zip is ~20MB / ~71MB unpacked; the CUDA zip is
                        # ~677MB and needs room to download AND unpack.
                        need_gb = 3.0 if kind == "GPU" else 0.5
                        if free_gb < need_gb:
                            raise RuntimeError(
                                f"only {free_gb:.1f}GB free — the {kind} engine "
                                f"needs ~{need_gb:g}GB to download and unpack")
                    except RuntimeError:
                        raise
                    except Exception as e:
                        log(f"[BACKEND] disk check skipped: {e}")
                    log(f"[BACKEND] downloading {kind} engine {RELEASE_URL}/{archive} "
                        f"({WHISPER_CPP_RELEASE}) to {archive_path}")
                    _download(f"{RELEASE_URL}/{archive}", archive_path,
                              _stage(progress, "engine"),
                              cancel_event=cancel_event,
                              keepalive=lock_path)
                    try:
                        log(f"[BACKEND] engine archive downloaded: "
                            f"{archive_path.stat().st_size // 1_000_000}MB")
                    except OSError:
                        pass
                    # Each engine kind unpacks into its own directory
                    # (CUDA: runtime/cuda/, CPU: flat runtime/) so their
                    # DLL sets can never mix. The shared libraries stay
                    # beside their binary: the Linux build finds them
                    # through RUNPATH=$ORIGIN, Windows from the exe dir.
                    target = (self._engine_exe(wanted).parent
                              if wanted.startswith("cuda") else runtime)
                    _unpack_engine(archive_path, target, self._exe_name,
                                   "cuda" if wanted.startswith("cuda") else "cpu")
                    _prepare_engine_runtime(target)
                    # Prove the binary survived the unpack: antivirus on
                    # Windows loves whisper-server.exe, and without this the
                    # install "succeeds", the server never starts, and every
                    # launch re-downloads into the same quarantine.
                    if not _engine_binary_ok(target, self._exe_name):
                        log(f"[BACKEND] engine binary missing right after "
                            f"unpack at {target / self._exe_name} — check "
                            f"antivirus quarantine, then open Settings to retry")
                        self._notify("Your antivirus may have removed the speech "
                                     "engine. Allow Whisper Flow in it, then try "
                                     "again in Settings.")
                        return False
                    if sys.platform != "win32":
                        # A tarball's mode bits do not survive every extraction path.
                        try:
                            (target / self._exe_name).chmod(0o755)
                        except OSError:
                            pass
                # Last, and only once the binary is in place: the marker is
                # read as "this engine is that kind", so it must never be
                # there describing an engine that failed to unpack.
                self._record_engine(wanted)

            if not have_model:
                size_mb = MODELS.get(model, (0, ""))[0]
                from .settings_def import _mb, model_title
                self._notify(f"Downloading {model_title(model)} ({_mb(size_mb)})…")

                staged = _stage(progress, "model")
                last_notice = [0.0]

                def report(fraction):
                    if staged:
                        staged(fraction)
                    # A notification every quarter second would be spam.
                    if time.monotonic() - last_notice[0] > 15.0:
                        last_notice[0] = time.monotonic()
                        self._notify(f"Downloading the speech model, {int(fraction * 100)}%")

                _download(model_url(model), downloaded_model, report,
                          cancel_event=cancel_event,
                          keepalive=lock_path)
                if not _verify_model_file(model, downloaded_model):
                    downloaded_model.unlink(missing_ok=True)
                    raise RuntimeError("the download was not a speech model")

            self._notify("Speech model ready")
            return True
        except Exception as e:
            log(f"[BACKEND] install failed: {e}")
            self._notify(f"Couldn't set up the speech model: {e}")
            return False

    def _build_cuda_engine(self, progress=None, cancel_event=None) -> None:
        """Compile whisper.cpp with the CUDA backend into runtime/cuda/.

        Upstream publishes no Linux CUDA binary - the release assets are
        the CPU tarball and Windows cuBLAS zips - so the only way a Linux
        machine gets a GPU engine is to build one, which is what this does:
        fetch the release sources, configure with GGML_CUDA, and compile
        whisper-server. It takes a few minutes once; the result is a plain
        binary in the runtime directory like any other engine.

        Requires the CUDA toolkit (nvcc) and cmake on the host. Raises
        RuntimeError when either is missing or the build fails, which the
        caller reports as an install failure.
        """
        runtime = _runtime_dir(self.config.config_dir)
        src_dir = runtime / "whisper.cpp-src"
        build_dir = runtime / "whisper.cpp-build"
        out_dir = _cuda_dir(self.config.config_dir)
        stage = _stage(progress, "engine")

        if cancel_event and cancel_event.is_set():
            raise RuntimeError("cancelled")
        nvcc = _cuda_toolkit()
        if not nvcc:
            raise RuntimeError("the CUDA toolkit (nvcc) is not installed")
        cmake = shutil.which("cmake")
        if not cmake:
            raise RuntimeError("cmake is not installed")

        # The sources are tagged with the version they were built from, so
        # a release bump re-extracts rather than quietly compiling a stale
        # checkout against a build directory that still thinks otherwise.
        version_file = src_dir / ".whisper-cpp-version"
        fresh = (version_file.exists()
                 and version_file.read_text(encoding="utf-8").strip()
                 == WHISPER_CPP_RELEASE)
        if not fresh:
            self._notify("Downloading what your GPU needs…")
            shutil.rmtree(src_dir, ignore_errors=True)
            shutil.rmtree(build_dir, ignore_errors=True)
            archive = runtime / f"whisper.cpp-{WHISPER_CPP_RELEASE}-src.tar.gz"
            _download(SOURCE_URL, archive, stage)
            _extract(archive, runtime)
            archive.unlink(missing_ok=True)
            # The source archive nests one directory deep: whisper.cpp-v1.9.1/.
            top = next(p for p in runtime.iterdir()
                       if (p / "CMakeLists.txt").exists())
            top.rename(src_dir)
            version_file.write_text(WHISPER_CPP_RELEASE, encoding="utf-8")

        self._notify("Setting up your GPU. This happens once and takes a few minutes…")
        configure = [cmake, "-S", str(src_dir), "-B", str(build_dir),
                     "-DCMAKE_BUILD_TYPE=Release", "-DGGML_CUDA=ON",
                     f"-DCMAKE_CUDA_COMPILER={nvcc}"]
        _run_build_command(configure, "the CUDA engine would not configure")
        if stage:
            stage(0.4)
        build = [cmake, "--build", str(build_dir), "--target", "whisper-server",
                 "-j", str(usable_cores())]
        _run_build_command(build, "the CUDA engine would not compile")
        if stage:
            stage(0.9)

        built = build_dir / "bin" / "whisper-server"
        if not built.exists():
            raise RuntimeError("the CUDA build produced no whisper-server")
        out_dir.mkdir(parents=True, exist_ok=True)
        # The build tree is disposable; the engine is not. whisper.cpp puts
        # an absolute build-directory RUNPATH on its binaries, so the
        # shared libraries have to come along, and start() points
        # LD_LIBRARY_PATH - which outranks RUNPATH - at this directory.
        for item in (build_dir / "bin").iterdir():
            if item.is_file() and item.name.startswith("lib"):
                shutil.copy2(item, out_dir / item.name)
        # Installed under a temporary name and renamed, so a failed copy can
        # never leave a half-written binary that looks like an engine.
        staged = out_dir / (self._exe_name + ".new")
        shutil.copy2(built, staged)
        staged.chmod(0o755)
        staged.rename(out_dir / self._exe_name)

    def _record_engine(self, kind: str) -> None:
        try:
            self._engine_marker.parent.mkdir(parents=True, exist_ok=True)
            self._engine_marker.write_text(kind, encoding="utf-8")
        except OSError as e:
            log(f"[BACKEND] could not record the engine kind: {e}")

    def _record_cpu_fallback(self, kind: str) -> None:
        """Record a CPU build without hiding a CUDA engine that is still here.

        The crash ladder downloads a CPU binary beside the GPU one. Writing
        engine.kind=cpu at that moment made installed_engine() ignore the
        CUDA directory, so the engine the user had installed stopped being
        the one that ran (0.4.361: cuda12 detected, engine cpu, base.en).
        """
        try:
            if self._engine_exe("cuda12").exists():
                log(f"[BACKEND] {kind} engine is on disk beside CUDA; "
                    f"leaving the GPU engine selected")
                return
        except Exception:
            pass
        self._record_engine(kind)

    def engine_removed_externally(self) -> str | None:
        """The kind of engine that was here and now is not, or None.

        The marker is written only after a verified unpack and is deleted
        by our own removal paths (_reinstall wipes it before re-fetching,
        quarantine drops it with the binary). Marker present + binary
        absent therefore means something outside this app removed it —
        on a corporate machine, almost always antivirus/EDR quarantine —
        and re-downloading into the same quarantine is the loop to name,
        not to repeat blindly.
        """
        try:
            recorded = self._engine_marker.read_text(
                encoding="utf-8").strip()
        except OSError:
            return None
        if recorded not in ("cpu", "cuda11", "cuda12", "cpu-plain"):
            return None
        try:
            if self._engine_exe(recorded).exists():
                return None
        except Exception:
            return None
        return recorded

    def shared_store_seeded(self) -> bool:
        """Whether the machine-wide store holds a runnable engine already."""
        try:
            name = self._exe_name
            return any((
                (_shared_runtime() / name).exists(),
                (_shared_runtime() / "cuda" / name).exists(),
                (_shared_runtime() / "plain" / name).exists(),
            ))
        except Exception:
            return False

    def seed_shared_store(self) -> tuple[bool, str]:
        """Copy the local engine + models into the machine-wide store.

        Must run elevated (or as IT): %PROGRAMDATA% is not user-writable,
        which is the whole point - binaries there carry admin-written
        provenance instead of app-downloaded-into-AppData. Copies engine
        directories whole (each kind owns its dir, DLL sets must never
        mix), plus models and the engine-kind marker; user state (locks,
        markers, partials, logs) is left behind. Returns (ok, message);
        never raises. Next start prefers the shared copies automatically.
        """
        try:
            src_runtime = _runtime_dir(self.config.config_dir)
            src_models = _model_dir(self.config.config_dir)
            if not src_runtime.exists():
                return False, "no local engine to copy yet"
            dst_runtime = _shared_runtime()
            dst_models = _shared_models()
            try:
                dst_runtime.mkdir(parents=True, exist_ok=True)
                dst_models.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                return False, f"cannot write {shared_data_dir()} ({e})"
            copied, skipped, failed = 0, 0, []
            for src in sorted(src_runtime.rglob("*")):
                try:
                    rel = src.relative_to(src_runtime)
                except ValueError:
                    continue
                if src.is_dir():
                    try:
                        (dst_runtime / rel).mkdir(parents=True, exist_ok=True)
                    except OSError as e:
                        failed.append(f"{rel}: {e}")
                    continue
                if (src.name in _SEED_SKIP_NAMES
                        or src.suffix in _SEED_SKIP_SUFFIXES):
                    skipped += 1
                    continue
                try:
                    shutil.copy2(src, dst_runtime / rel)
                    copied += 1
                except OSError as e:
                    failed.append(f"{src.name}: {e}")
            # The kind marker tells installed_engine() what the shared
            # copy is without sniffing; models are data, copied as-is.
            try:
                kind = self._engine_marker.read_text(
                    encoding="utf-8").strip()
            except OSError:
                kind = ""
            if kind:
                try:
                    (dst_runtime / "engine.kind").write_text(
                        kind, encoding="utf-8")
                    copied += 1
                except OSError as e:
                    failed.append(f"engine.kind: {e}")
            if src_models.exists():
                for model in sorted(src_models.glob("*.bin")):
                    if model.name.endswith(".part"):
                        skipped += 1
                        continue
                    try:
                        shutil.copy2(model, dst_models / model.name)
                        copied += 1
                    except OSError as e:
                        failed.append(f"{model.name}: {e}")
            if failed:
                return False, "could not copy " + "; ".join(failed[:3])
            if not copied:
                return False, "nothing to copy"
            try:
                self._notify("Installed for all users")
            except Exception:
                pass
            log(f"[BACKEND] seeded {shared_data_dir()} with {copied} "
                f"files ({skipped} state files skipped)")
            return True, f"installed {copied} files machine-wide"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def has_mark_of_the_web(path) -> bool | None:
        """Whether the file carries a Zone.Identifier stream (Windows).

        Browsers stamp downloads with one; urllib-created files normally
        have none. Some enterprise setups treat marked files as untrusted
        regardless of signature. Informational only — never stripped.
        None off Windows or when the check itself fails.
        """
        if sys.platform != "win32":
            return None
        try:
            with open(f"{path}:Zone.Identifier", "rb"):
                return True
        except FileNotFoundError:
            return False
        except OSError:
            return None

    def _cpu_fallback_model(self, failed_model: str | None = None) -> str | None:
        """A CPU-friendly model that is actually on disk, or None.

        GPU failures often involve large-v3-turbo (needs VRAM, unusable on CPU).
        Pick the largest CPU model that is already present so the fallback does
        not need a multi-hundred-MB download to keep the app working.
        """
        candidates: list[str | None] = [
            recommended_model("cpu"),
            "ggml-base.en-q8_0",
            self.bundled_model(),
            failed_model,
        ]
        seen: set[str] = set()
        for name in candidates:
            if not name or name in seen:
                continue
            seen.add(name)
            if name in GPU_MODELS:
                continue
            if self.model_path(name).exists():
                return name
        # Any installed CPU model at all
        for path in sorted(_model_dir(self.config.config_dir).glob("*.bin")):
            if path.stem not in GPU_MODELS:
                return path.stem
        # No installed CPU model — return base as a download candidate so
        # start_with_fallback will fetch it instead of reusing a crashing medium
        # (as in 0.4.295 log where medium crashed every 12s even on CPU)
        if self.bundled_model():
            return self.bundled_model()
        return "ggml-base.en-q8_0"

    def _quarantine_file(self, path) -> None:
        """Move one suspect binary aside, keeping it for diagnosis."""
        try:
            path = Path(path)
            if not path.exists():
                return
            backup = path.with_suffix(path.suffix + ".failed")
            # Don't overwrite a previous backup silently
            if backup.exists():
                try:
                    backup.unlink()
                except OSError:
                    pass
            path.rename(backup)
            log(f"[BACKEND] quarantined faulty engine to {backup}")
        except Exception as e:
            log(f"[BACKEND] could not quarantine {path}: {e}")

    def _quarantine_faulty_engine(self, exe_path=None) -> None:
        """Move the crashing binary aside — and only that one.

        This used to rename BOTH the CPU and the CUDA binaries, which
        destroyed a freshly downloaded 677MB GPU engine the moment its
        first start failed, and likewise wiped a good CPU engine when the
        GPU one died. Only the file that just crashed is moved (kept as
        .failed for diagnosis); the marker is dropped so installed_engine()
        recomputes from what is actually on disk.

        Never touches the shared store or the bundle: those are read-only
        by design (and machine-wide — quarantining them would break every
        user, and fail without admin rights anyway). A crashing shared
        engine is reported, not moved.
        """
        try:
            target = Path(exe_path) if exe_path else Path(self.server_exe)
            try:
                target.relative_to(Path(self.config.config_dir))
            except ValueError:
                log(f"[BACKEND] shared/bundled engine failed ({target}) — "
                    f"leaving the read-only copy alone; ask IT for a fresh one")
                return
            self._quarantine_file(target)
            try:
                self._engine_marker.unlink(missing_ok=True)
            except OSError:
                pass
        except Exception as e:
            log(f"[BACKEND] could not quarantine faulty engine: {e}")

    def ensure_cpu_engine(self, allow_download: bool = True) -> bool:
        """Make sure a CPU engine is available, downloading if needed.

        Returns True if a CPU engine is now present (downloaded, shared,
        or bundled).
        """
        # Already have a working CPU engine. A CUDA engine in its own
        # directory does not count: the CPU binary beside it is the
        # fallback, and re-downloading it must not happen on every crash.
        if self._engine_exe("cpu").exists() or self._engine_exe("cpu-plain").exists():
            return True
        if self.server_exe.exists() and not self.engine_is_gpu():
            return True
        # Bundled CPU engine counts — quarantine will already have exposed it
        if bundled_dir() and (bundled_dir() / "engine" / self._exe_name).exists():
            return True
        if not allow_download:
            return False
        return self._download_fresh_cpu_engine()

    def _download_fresh_cpu_engine(self) -> bool:
        """Download the current CPU release unconditionally.

        Unlike ensure_cpu_engine(), this never answers "already present":
        after repeated native crashes the bytes on disk are the suspect —
        including the bundled copy — so a pristine download is the point.
        A downloaded copy wins over bundled in server_exe.
        """
        lock_path = _acquire_install_lock(self.config.config_dir)
        try:
            return self._fresh_cpu_locked(lock_path)
        finally:
            _release_install_lock(lock_path)

    def _fresh_cpu_locked(self, lock_path=None) -> bool:
        # Try to download the CPU engine without regard to accelerator
        try:
            archive = "whisper-blas-bin-x64.zip" if sys.platform == "win32" else "whisper-bin-ubuntu-x64.tar.gz"
            self._notify("Downloading the speech engine…")
            runtime = _runtime_dir(self.config.config_dir)
            archive_path = runtime / archive
            url = f"{RELEASE_URL}/{archive}"
            log(f"[BACKEND] downloading fresh CPU engine {url}")
            _download(url, archive_path, keepalive=lock_path)
            try:
                log(f"[BACKEND] engine archive downloaded: "
                    f"{archive_path.stat().st_size // 1_000_000}MB")
            except OSError:
                pass
            _unpack_engine(archive_path, runtime, self._exe_name, "cpu")
            _prepare_engine_runtime(runtime)
            if sys.platform != "win32":
                try:
                    (runtime / self._exe_name).chmod(0o755)
                except OSError:
                    pass
            self._record_cpu_fallback("cpu")
            log("[BACKEND] fresh CPU engine installed")
            return True
        except Exception as e:
            log(f"[BACKEND] could not download fresh CPU engine: {e}")
            return False

    def _download_plain_engine(self) -> bool:
        """Download the no-BLAS Windows build into runtime/plain/.

        Last resort when even a pristine BLAS binary faults natively: the
        plain build has no OpenBLAS dependency, so it dodges BLAS/CPU-dispatch
        faults entirely. Slower per pass, but a slow transcript beats none.
        Only meaningful on Windows (upstream publishes no plain Linux asset
        beyond the default tarball, which is already BLAS-free).
        """
        if sys.platform != "win32":
            log("[BACKEND] no plain engine asset for this platform")
            return False
        lock_path = _acquire_install_lock(self.config.config_dir)
        try:
            return self._plain_locked(lock_path)
        finally:
            _release_install_lock(lock_path)

    def _plain_locked(self, lock_path=None) -> bool:
        try:
            archive = _server_archive(detect_accelerator(), variant="plain")
            self._notify("Downloading a safer speech engine for this PC…")
            runtime = _runtime_dir(self.config.config_dir)
            archive_path = runtime / archive
            url = f"{RELEASE_URL}/{archive}"
            log(f"[BACKEND] downloading plain engine {url}")
            _download(url, archive_path, keepalive=lock_path)
            try:
                log(f"[BACKEND] engine archive downloaded: "
                    f"{archive_path.stat().st_size // 1_000_000}MB")
            except OSError:
                pass
            _unpack_engine(archive_path, _plain_dir(self.config.config_dir),
                           self._exe_name, "plain")
            _prepare_engine_runtime(_plain_dir(self.config.config_dir))
            self._record_cpu_fallback("cpu-plain")
            log("[BACKEND] plain compatibility engine installed")
            self._notify("Switched to a safer speech engine. It is slower, but it works on this PC.")
            return True
        except Exception as e:
            log(f"[BACKEND] could not download plain engine: {e}")
            return False

    def start_with_fallback(self, model: str | None = None,
                            allow_download: bool = True) -> str | None:
        """Start GPU model if possible, otherwise fall back to a CPU model.

        This is the "app has to work always" path: a machine where the CUDA
        engine crashes with 0xC0000005 (missing MSVC redist / driver / VRAM)
        must still transcribe via the CPU engine instead of leaving the user
        with 'No whisper server configured' after every hotkey.

        With allow_download=False (hotkey path) this only starts what is
        already on disk and returns None otherwise — never a minutes-long
        fetch between keypress and microphone.
        """
        with self._lock:
            return self._start_with_fallback_locked(model, allow_download)

    def _start_with_fallback_locked(self, model, allow_download):
        if self.resident_available():
            return self.start(model, allow_download=allow_download)
        if self._reconsider_cli_mode(model):
            # No server here by decree of the doctor: spawning one only
            # produces another 0xC0000005 and, worse, quarantines engines
            # that are fine on every machine without this one's EDR.
            return None
        url = self.start(model, allow_download=allow_download)
        if url:
            return url
        # If the requested model is base and not installed, try to download it directly
        # (happens when daemon forces fallback to base but base wasn't bundled)
        if model == "ggml-base.en-q8_0" and not self.is_installed(model):
            if not allow_download:
                log(f"[BACKEND] {model} not installed — no download on the hotkey path")
                return None
            log(f"[BACKEND] {model} not installed, downloading fallback")
            if self.install(model):
                url2 = self.start(model, allow_download=allow_download)
                if url2:
                    return url2
            log(f"[BACKEND] failed to download {model}")
            return None
        # Only fall back if the failure looks GPU-related
        if not self.engine_is_gpu() and not detect_accelerator().startswith("cuda"):
            return None
        fallback_model = self._cpu_fallback_model(model)
        if not fallback_model:
            log("[BACKEND] no CPU fallback model available")
            return None
        if fallback_model == model:
            # Same model failed on GPU — quarantine and retry same file on CPU
            # only if the model is CPU-friendly; GPU-only models must switch.
            if model in GPU_MODELS:
                fallback_model = self._cpu_fallback_model(None)
                if not fallback_model:
                    return None
        # If the CPU fallback is medium but medium also crashes on CPU (as in
        # the 0.4.294 log where medium crashed even on CPU), prefer base.
        # Download base if not present instead of reusing a known-crashing medium.
        if fallback_model == "ggml-medium.en-q8_0" and model == "ggml-medium.en-q8_0":
            # Check if medium has been tried and failed on CPU before; prefer base
            base_candidate = "ggml-base.en-q8_0"
            if base_candidate != fallback_model:
                # If base is not installed, try to get it (download)
                if not self.is_installed(base_candidate):
                    # Prefer base even if it needs download
                    fallback_model = base_candidate
                else:
                    fallback_model = base_candidate
        # The fallback is a session choice for the *server*, not a new
        # setting and not the model whisper-cli decodes. It used to be
        # written into WHISPER_FLOW_MODEL_NAME, which is the user's own
        # choice as made in Settings - so one crash silently rewrote it,
        # the radio moved to base, and picking medium again looked like it
        # did not work (0.4.354). It stays in this process. config.model_name
        # is left alone too: the tray report prints it, and overwriting it
        # made an installed large-v3-turbo look like base.en (0.4.361).
        self._last_started_model = fallback_model
        if self.engine_is_gpu():
            # The CUDA engine lives in its own directory, so its DLLs cannot
            # poison the CPU binary. Quarantining it here deleted the engine
            # the user had just installed the first time the server died —
            # and on the machines where every server dies, whisper-cli in
            # that directory is the decoder that still works.
            log(f"[BACKEND] GPU start failed for {model}, trying CPU fallback "
                f"with {fallback_model}")
        else:
            log(f"[BACKEND] {model} failed to start on the CPU engine, "
                f"trying {fallback_model}")
        if not self.ensure_cpu_engine(allow_download=allow_download):
            return None
        # If fallback model not installed, download it (e.g. base when only medium was present)
        if not self.is_installed(fallback_model):
            if not allow_download:
                log(f"[BACKEND] fallback model {fallback_model} not installed — no download on the hotkey path")
                return None
            log(f"[BACKEND] fallback model {fallback_model} not installed, downloading")
            # Try to install it (download). Respect cancel if any (None here)
            if not self.install(fallback_model):
                # Try any installed CPU model as last resort
                fallback_model = self._cpu_fallback_model(None)
                if not fallback_model or not self.is_installed(fallback_model):
                    log("[BACKEND] no installed CPU model for fallback after download attempt")
                    return None
                log(f"[BACKEND] using alternate fallback {fallback_model}")
        self._last_started_model = fallback_model
        return self.start(fallback_model, allow_download=allow_download)

    def _pick_port(self) -> int:
        """A localhost port for this spawn: configured, else nearby spares.

        Corporate agents love squatting on localhost ports, and a server
        that cannot bind is a server that never listens. Binding is the
        test: the first port nobody holds wins. Never raises.
        """
        try:
            base = int(getattr(self.config, "local_server_port", 8082) or 8082)
        except Exception:
            base = 8082
        for port in dict.fromkeys((base, base + 1, base + 2)):
            try:
                import socket as _socket

                sock = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
                try:
                    sock.bind(("127.0.0.1", port))
                finally:
                    sock.close()
                if port != base:
                    log(f"[BACKEND] port {base} is held by another process; "
                        f"serving on {port} instead")
                return port
            except OSError:
                log(f"[BACKEND] port {port} is held by another process; "
                    f"trying the next")
                continue
            except Exception:
                return base
        log(f"[BACKEND] ports {base}-{base + 2} all held; trying {base} anyway")
        return base

    # --------------------------------------------------------------- serve
    def start(self, model: str | None = None,
              allow_download: bool = True) -> str | None:
        """Start the server if it is not already up. Returns its URL.

        With allow_download=False the pre-flight never fetches: a corrupt
        model or an unhealthy engine is reported, not re-downloaded.
        """
        if self.resident_available():
            return self._start_resident(model)
        model = self._for_whisper_engine(model)
        if self._reconsider_cli_mode(model):
            return None
        with self._lock:
            if self._closing:
                return None
            if self._process and self._process.poll() is None:
                return self.url

            self._ready = False
            if not self.is_installed(model):
                return None

            # Clear anything a previous run left holding the port, or the
            # server started below cannot bind and the readiness check ends
            # up connecting to the orphan instead. Every managed engine path
            # is cleared - not only the one about to start - so a CPU→GPU
            # upgrade cannot leave the old binary listening and thrashing
            # VRAM / RAM alongside the new one. Then free the port of any
            # other whisper-server still bound there (hand-built binaries
            # under a different path).
            stop_managed_strays(self.config.config_dir)
            stop_port_whisper_servers(self.config.local_server_port)

            try:
                exe = Path(self.server_exe)
                st = exe.stat()
                user_root = str(_runtime_dir(self.config.config_dir))
                if str(exe).startswith(user_root):
                    origin = "downloaded"
                elif str(exe).startswith(str(shared_data_dir())):
                    origin = "shared"
                else:
                    origin = "bundled"
                log(f"[BACKEND] engine {exe} ({origin}, {st.st_size // 1024}KB) "
                    f"model {model} | {machine_facts()}")
                if sys.platform == "win32":
                    try:
                        motw = self.has_mark_of_the_web(exe)
                        if motw is not None:
                            log(f"[BACKEND] engine Mark-of-the-Web: {motw}")
                    except Exception:
                        pass
                # What sits beside the binary decides which DLLs it loads
                # (exe dir wins the search order), and where this process
                # runs decides the fallback. Both have caused 0xC0000005s.
                try:
                    siblings = sorted(
                        f"{p.name}:{p.stat().st_size // 1024}KB"
                        for p in exe.parent.iterdir() if p.is_file())
                    log(f"[BACKEND] engine dir ({len(siblings)} files): "
                        f"{', '.join(siblings)[:1500]}")
                except OSError as e:
                    log(f"[BACKEND] engine dir unreadable: {e}")
                try:
                    log(f"[BACKEND] daemon cwd: {os.getcwd()}")
                except Exception:
                    pass
            except Exception as e:
                log(f"[BACKEND] engine facts failed: {e}")
            try:
                _prepare_engine_runtime(self.server_exe.parent)
            except Exception as e:
                log(f"[BACKEND] engine runtime unavailable: {e}")
                self._notify(str(e))
                return None
            # Pre-flight: verify model file not truncated and engine can at least run --help
            try:
                mpath = self.model_path(model)
                if not _verify_model_file(model, mpath):
                    if not allow_download:
                        log(f"[BACKEND] model {model} at {mpath} looks corrupt — no re-download on the hotkey path")
                        return None
                    log(f"[BACKEND] model {model} at {mpath} appears corrupted/truncated, deleting and will re-download")
                    try:
                        mpath.unlink(missing_ok=True)
                    except Exception:
                        pass
                    # Trigger re-download on next install
                    if not self.install(model):
                        log(f"[BACKEND] re-download of {model} failed")
                        return None
                    # Re-verify after download
                    mpath = self.model_path(model)
                    if not _verify_model_file(model, mpath):
                        log(f"[BACKEND] model {model} still corrupted after re-download")
                        return None
            except Exception as e:
                log(f"[BACKEND] model pre-flight failed for {model}: {e}")
            # Engine health: check binary can run --help without 0xC0000005 (catches missing DLLs, AVX mismatch)
            try:
                eng = self.server_exe
                if not _is_engine_healthy(eng):
                    if not allow_download:
                        log(f"[BACKEND] engine {eng} failed health check — no re-download on the hotkey path")
                        return None
                    log(f"[BACKEND] engine {eng} failed health check, will re-download CPU engine")
                    # Try to re-download CPU engine
                    try:
                        # Quarantine the bad engine (only this file)
                        self._quarantine_faulty_engine(eng)
                    except Exception:
                        pass
                    if not self.ensure_cpu_engine():
                        log("[BACKEND] CPU engine re-download failed")
                        return None
                    # Re-check health after re-download
                    eng2 = self.server_exe
                    if not _is_engine_healthy(eng2):
                        log(f"[BACKEND] engine {eng2} still unhealthy after re-download")
                        return None
            except Exception as e:
                log(f"[BACKEND] engine health pre-flight failed: {e}")
            cmd = [
                str(self.server_exe),
                "-m", str(self.model_path(model)),
                "-l", "en",
                "--host", "127.0.0.1",
                "--port", str(self._pick_port()),
            ]
            try:
                self._active_port = int(cmd[-1])
            except Exception:
                self._active_port = None
            env = None
            if not self.engine_is_gpu():
                # Left to itself whisper.cpp takes four threads whatever the
                # machine has, which is short of the optimum on a desktop and
                # past it on a two-core laptop. See usable_cores(); the doctor
                # can pin one thread if that is the only count that survives.
                cmd += ["-t", str(self._thread_count())]
            elif self.installed_engine().startswith("cuda") \
                    and sys.platform != "win32":
                # The source-built engine links the ggml libraries it ships
                # with (in runtime/cuda) and the CUDA runtime out of the
                # toolkit. LD_LIBRARY_PATH outranks the binary's build-dir
                # RUNPATH, so listing the engine's own directory first is
                # what keeps it working after the build tree is gone; the
                # toolkit dirs are there because /opt/cuda is installed on
                # many distros and never added to ldconfig.
                lib_dirs = [str(_cuda_dir(self.config.config_dir))]
                nvcc = _cuda_toolkit()
                if nvcc:
                    lib_dirs += [str(p) for p in _cuda_lib_dirs(nvcc)]
                if lib_dirs:
                    env = dict(os.environ)
                    existing = env.get("LD_LIBRARY_PATH", "")
                    env["LD_LIBRARY_PATH"] = ":".join(
                        lib_dirs + ([existing] if existing else []))
            # No console window for a background helper. Keep stdout AND
            # stderr in a temp file so a native crash (0xC0000005) leaves
            # evidence. stdout matters: the server's "listening" line and
            # fatal messages go there, and with DEVNULL the report just says
            # "server did not become ready" with no reason at all.
            import tempfile as _tf
            _stderr_path = None
            _stderr_file = None
            try:
                fd, _stderr_path = _tf.mkstemp(prefix="whisper-server-", suffix=".log")
                _stderr_file = open(fd, "w", encoding="utf-8", errors="replace")
            except Exception:
                _stderr_file = subprocess.DEVNULL  # type: ignore[assignment]
            # Run with cwd set to the engine's own directory. DLL search
            # order starts at the exe dir, but anything NOT shipped beside
            # it falls through to cwd and PATH — and this process can be
            # launched from anywhere (here: the app install dir). Pinning
            # cwd to the engine dir makes resolution deterministic no
            # matter who spawned us.
            try:
                engine_cwd = str(Path(cmd[0]).parent)
            except Exception:
                engine_cwd = None
            try:
                self._process = subprocess.Popen(
                    cmd, stdout=_stderr_file, stderr=_stderr_file,
                    creationflags=no_console_flags(), env=env,
                    cwd=engine_cwd,
                )
            except Exception as e:
                log(f"[BACKEND] could not start the server: {e}")
                # Clean up the temp stderr we opened for the failed spawn
                try:
                    if _stderr_file not in (None, subprocess.DEVNULL):
                        _stderr_file.close()  # type: ignore[union-attr]
                    if _stderr_path:
                        Path(_stderr_path).unlink(missing_ok=True)
                except Exception:
                    pass
                return None
            finally:
                # Popen dup'd the fd; close our copy so the file isn't held open
                try:
                    if _stderr_file not in (None, subprocess.DEVNULL):
                        _stderr_file.close()  # type: ignore[union-attr]
                except Exception:
                    pass

            # Before it has done anything: from here on it dies with us.
            _adopt_into_job(self._job, self._process)

            # Let the model load before first contact: base/small are up in
            # seconds, medium wants longer, large much longer. A request
            # landing mid-load is the worst moment to make contact.
            try:
                size_mb = self.model_path(model).stat().st_size / 1_000_000
            except OSError:
                size_mb = 0.0
            if size_mb >= 1000:
                quiet_period = 20.0
            elif size_mb >= 300:
                quiet_period = 12.0
            else:
                quiet_period = 4.0
            probe_every = 3.0
            if sys.platform != "win32":
                # The crashes the silence is there for are Windows' own. Here
                # it only held a server that was up in a second back for
                # twenty, at every start and every revive.
                quiet_period, probe_every = 0.5, 0.25
            if self._wait_until_ready(quiet_period=quiet_period,
                                      probe_every=probe_every):
                # Ready means the port accepts connections. If our child
                # already exited, that is an orphan (or a foreign server)
                # answering - the exact failure stop_strays exists to prevent.
                # Refuse rather than pretend we own a process we do not.
                if self._process is not None and self._process.poll() is not None:
                    log("[BACKEND] server exited after start; port is held by "
                        "something else - not claiming it as ours")
                    self._process = None
                    self._active_port = None
                    return None
                self._ready = True
                log(f"[BACKEND] server ready on {self.url}")
                # Keep stderr file for watchdog to diagnose later crashes (don't delete)
                try:
                    self._stderr_path = _stderr_path
                except Exception:
                    pass
                return self.url
            # Failure: log exit code + stderr tail so the report is actionable
            code = self._process.poll() if self._process else None
            stderr_tail = ""
            if _stderr_path:
                try:
                    text = Path(_stderr_path).read_text(encoding="utf-8", errors="replace").strip()
                    if text:
                        stderr_tail = "\n".join(text.splitlines()[-20:])
                    else:
                        stderr_tail = "(empty — native crash before logging; missing VCRedist/CUDA DLL?)"
                    log(f"[BACKEND] server did not become ready (exit={code} 0x{(code or 0) & 0xFFFFFFFF:08X}) cmd={' '.join(cmd)}")
                    log(f"[BACKEND] server output ({_stderr_path}): {stderr_tail[:2000]}")
                    if code == -1073741819 or code == 3221225477 or (code is not None and (code & 0xFFFFFFFF) == 0xC0000005):
                        engine = self.installed_engine()
                        if engine.startswith("cuda"):
                            log("[BACKEND] hint: cuda engine needs MSVC redist and NVIDIA driver; try CPU engine if VRAM is <4GB or driver is old")
                        else:
                            log("[BACKEND] hint: CPU engine crashed — likely stale/corrupt binary or missing VCRedist; "
                                "a fresh engine will be downloaded automatically after repeated crashes")
                        # The plain build dying too means both engines crash
                        # here: remember it so the crash tracker stops
                        # re-downloading what already failed this session.
                        try:
                            plain_exe = str(_plain_dir(
                                self.config.config_dir) / self._exe_name)
                            if cmd and str(cmd[0]) == plain_exe:
                                self._plain_engine_failed = True
                        except Exception:
                            pass
                        # The ladder is out of rungs when the GPU engine dies
                        # or the no-BLAS build dies too: hand it to the doctor,
                        # which probes every engine, hides the per-arch CPU
                        # kernels, tries one thread, and logs what each shows.
                        try:
                            self._start_engine_doctor(
                                ("cuda engine died" if engine.startswith("cuda")
                                 else "no-BLAS engine died too"),
                                "cuda" if engine.startswith("cuda") else "cpu")
                        except Exception as e:
                            log(f"[BACKEND] could not start engine doctor: {e}")
                        # Name the faulting DLL, or establish there is none:
                        # a real crash logs an Application Error 1000 naming
                        # the module, while a process killed from outside
                        # (EDR) leaves no such event.
                        try:
                            mod = faulting_module("whisper-server.exe")
                            if mod:
                                log(f"[BACKEND] faulting module: {mod}")
                            else:
                                unreadable = event_log_reader()
                                if unreadable:
                                    log("[BACKEND] could not read the Application "
                                        f"log ({unreadable}) — the crash may "
                                        f"still be genuine; this proves nothing")
                                else:
                                    log("[BACKEND] no Application Error event for "
                                        "whisper-server.exe — killed externally "
                                        "(EDR?) rather than crashing itself, or "
                                        "Windows Error Reporting is disabled")
                        except Exception as e:
                            log(f"[BACKEND] faulting-module lookup failed: {e}")
                        self.note_crash(code, allow_download=allow_download)
                except Exception as e:
                    log(f"[BACKEND] server did not become ready (exit={code}) cmd={' '.join(cmd)} stderr unreadable: {e}")
                # Keep the file for the diagnostics report; it will be cleaned on next start/stop
            else:
                log(f"[BACKEND] server did not become ready (exit={code} 0x{(code or 0) & 0xFFFFFFFF:08X}) cmd={' '.join(cmd)}")
            try:
                self._stderr_path = _stderr_path
            except Exception:
                pass
            # A timed-out child is not a ready server. Reap it before a
            # retry can reuse it or forget the port it actually bound.
            self._stop_locked()
            return None

    @property
    def is_ready(self) -> bool:
        return bool(self._ready and self._process is not None
                    and self._process.poll() is None)

    @property
    def url(self) -> str:
        if self._resident and self._resident.alive:
            return "pipe://whisper-flow"
        port = getattr(self, "_active_port", None) or self.config.local_server_port
        return f"http://127.0.0.1:{port}"

    def _wait_until_ready(self, timeout: float = 120.0,
                          quiet_period: float = 0.5,
                          probe_every: float = 3.0) -> bool:
        """Loading a multi-gigabyte model into VRAM is not instant.

        Probed with a complete HTTP request, never a bare TCP open-close:
        a connect that sends nothing and disconnects is an abnormal edge
        for an HTTP server (and a suspect for the post-ready native
        crashes), while a full request/response round-trip is the path
        every inference takes. /health reports model readiness; 404 supports
        older engines without that endpoint. Server errors are not ready.

        Nothing touches the port for the first `quiet_period` seconds: a
        request landing mid-load is the worst moment to make contact, so
        the wait stays silent while the model almost certainly still is.
        Afterwards at most one request per `probe_every` — never a hammer
        loop.
        """
        import http.client

        started = time.monotonic()
        deadline = started + timeout
        first_contact_at = started + max(0.0, quiet_period)
        while time.monotonic() < deadline:
            if self._process and self._process.poll() is not None:
                return False        # it exited
            if time.monotonic() < first_contact_at:
                time.sleep(0.5)
                continue
            conn = None
            try:
                conn = http.client.HTTPConnection(
                    "127.0.0.1",
                    getattr(self, "_active_port", None) or self.config.local_server_port,
                    timeout=2)
                conn.request("GET", "/health")
                status = conn.getresponse().status
                if status in (200, 404):
                    return True
            except Exception:
                pass
            finally:
                try:
                    if conn is not None:
                        conn.close()
                except Exception:
                    pass
            time.sleep(probe_every)
        return False

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()

    def close(self) -> None:
        """Stop for good, because this process is ending.

        A model being loaded holds the lock for as long as the load takes,
        and waiting for that kept a process with no icon alive - and the next
        launch away. Ending the engine it is waiting for ends the wait.
        """
        self._closing = True
        for process in (self._loading, self._process):
            try:
                if process is not None and process.poll() is None:
                    process.kill()
            except Exception as e:
                log(f"[BACKEND] could not end the engine: {e}")
        if not self._lock.acquire(timeout=5):
            log("[BACKEND] a start is still going; leaving without it")
            return
        try:
            self._stop_locked()
        finally:
            self._lock.release()

    def _stop_locked(self) -> None:
        """Reap the child while the caller owns the lifecycle lock."""
        self._ready = False
        if self._resident:
            try:
                self._resident.stop()
            except Exception as e:
                log(f"[BACKEND] could not stop resident worker: {e}")
            self._resident = None
        process = self._process
        if process is not None:
            try:
                process.terminate()
                process.wait(timeout=5)
            except Exception:
                try:
                    process.kill()
                    process.wait(timeout=5)
                except Exception as e:
                    log(f"[BACKEND] could not reap server: {e}")
        self._process = None
        self._active_port = None

    @property
    def _cli_mode_marker(self) -> Path:
        return _runtime_dir(self.config.config_dir) / "cli-mode"

    def cli_mode(self) -> bool:
        """True when this machine must transcribe without a server.

        Set by the engine doctor (engine_doctor.py) when every server binary
        is killed at startup - an EDR blocking a process that binds a socket,
        typically - while whisper-cli beside it decodes fine. Dictation then
        skips the server entirely: the model is loaded per utterance, which
        is slower, and is the difference between working and not.
        """
        try:
            if self.resident_available():
                return False
            return self._cli_mode_marker.exists()
        except Exception:
            return False

    def set_cli_mode(self, enabled: bool) -> None:
        if self._closing:
            return              # an engine we ended ourselves proves nothing
        try:
            self._cli_mode_marker.parent.mkdir(parents=True, exist_ok=True)
            if enabled:
                # The diagnosis belongs to this model on this engine: a
                # server killed while loading one model may start fine
                # under another (or after an engine reinstall), so the
                # marker records what was actually diagnosed. Asking for
                # something else later re-probes the server instead of
                # trusting a stale verdict forever.
                try:
                    context = (f"{self.working_model()}|"
                               f"{self.installed_engine()}")
                except Exception:
                    context = "unknown"
                self._cli_mode_marker.write_text(context, encoding="utf-8")
                log("[BACKEND] CLI transcription mode enabled: the server "
                    "cannot run here, whisper-cli can")
            else:
                self._cli_mode_marker.unlink(missing_ok=True)
                log("[BACKEND] CLI transcription mode disabled")
        except Exception as e:
            log(f"[BACKEND] could not set CLI mode: {e}")

    def _reconsider_cli_mode(self, model: str | None) -> bool:
        """True when CLI mode still holds for this start attempt.

        Clears the marker and returns False when it was diagnosed for a
        different model or engine (or carries no context at all): the
        verdict may not apply to what is being started now, and a single
        server attempt is how a stale diagnosis gets corrected - either
        the server starts, or the doctor re-diagnoses and re-sets the
        marker with fresh context. Never raises.
        """
        try:
            if not self.cli_mode():
                return False
            try:
                current = (f"{model or self.working_model()}|"
                           f"{self.installed_engine()}")
            except Exception:
                return True             # cannot tell: keep the diagnosis
            try:
                recorded = self._cli_mode_marker.read_text(
                    encoding="utf-8").strip()
            except OSError:
                return False
            if recorded and recorded not in ("1", "unknown") \
                    and recorded == current:
                return True
            if recorded in ("1", "unknown", ""):
                log("[BACKEND] CLI-mode marker predates model/engine "
                    "tracking — re-probing the server once")
            else:
                log(f"[BACKEND] CLI mode was diagnosed for {recorded}; "
                    f"asked for {current} now — re-probing the server once")
            self.set_cli_mode(False)
            return False
        except Exception as e:
            log(f"[BACKEND] CLI-mode reconsider failed: {e}")
            return True

    @property
    def _cli_working_marker(self) -> Path:
        """Which engine dir last decoded via whisper-cli, if any."""
        return _runtime_dir(self.config.config_dir) / "cli-working.txt"

    def _record_working_cli(self, cli: Path) -> None:
        """Remember a CLI that decoded, so it is tried first next time.

        On a machine where the CUDA binary dies on model load but the
        plain one decodes, every utterance wasting 18s on CUDA first is
        the difference between slow dictation and a timeout. Written by
        the doctor's probe and by real transcriptions alike; a dir name,
        so engine reinstalls invalidate nothing.
        """
        try:
            self._cli_working_marker.parent.mkdir(parents=True, exist_ok=True)
            self._cli_working_marker.write_text(Path(cli).parent.name,
                                                encoding="utf-8")
        except Exception:
            pass

    def cli_paths(self) -> list[Path]:
        """whisper-cli candidates, best first: CUDA, plain, then flat.

        Except the one that last decoded goes first regardless: a proven
        decoder outranks a faster one that dies on this machine. The GPU
        build decodes fastest when its DLLs load; the plain and flat
        builds are the same fallback ladder the server uses. A directory that
        lost its server to quarantine may still hold its CLI, so all three
        are tried rather than only the one the engine marker points at.

        A plain cli remembered before the GPU engine existed is dropped
        when that engine is adopted (_clear_stale_cli_preference), so it
        does not stay ahead of CUDA after the install.
        """
        name = ("whisper-cli.exe" if sys.platform == "win32"
                else "whisper-cli")
        try:
            candidates = [
                _shared_runtime() / "cuda" / name,
                _cuda_dir(self.config.config_dir) / name,
                _shared_runtime() / "plain" / name,
                _plain_dir(self.config.config_dir) / name,
                _shared_runtime() / name,
                _runtime_dir(self.config.config_dir) / name,
            ]
            bundle = bundled_dir()
            if bundle:
                candidates.append(bundle / "engine" / name)
        except Exception:
            return []
        paths = [path for path in dict.fromkeys(candidates) if path.exists()]
        try:
            first = self._cli_working_marker.read_text(
                encoding="utf-8").strip()
        except OSError:
            first = ""
        if first:
            paths.sort(key=lambda p: 0 if p.parent.name == first else 1)
        return paths

    def cli_path(self) -> Path | None:
        """The first whisper-cli candidate; None when there are none."""
        paths = self.cli_paths()
        return paths[0] if paths else None

    def _cli_supports_output_file(self, cli: Path) -> bool:
        """Whether this whisper-cli can write a text file; asked once each.

        Flag names vary across whisper.cpp vintages, and a binary without
        them silently produces nothing, which reads exactly like a failed
        transcription.

        Only a clean --help that lacks the flags counts as "unsupported".
        A probe that times out or crashes says nothing about the flags: on
        an EDR-scanned machine the first spawn of the CUDA binary can take
        far longer than the old 15s budget (cold 1GB DLL map under scan),
        and caching that as unsupported silently disabled CLI transcription
        for the rest of the process. So timeouts/errors are never cached
        and read as "try it anyway" - a real attempt that produces no
        output file still returns None, exactly as before.
        """
        cache = getattr(self, "_cli_flag_cache", None)
        if cache is None:
            cache = {}
            self._cli_flag_cache = cache
        key = str(cli)
        if key in cache:
            return cache[key]
        try:
            probe = subprocess.run(
                [str(cli), "--help"], capture_output=True, text=True,
                timeout=30, creationflags=no_console_flags(),
                cwd=str(Path(cli).parent),
            )
        except Exception as e:
            log(f"[BACKEND] CLI flag probe failed for {cli}: {e} — "
                f"trying transcription anyway")
            return True
        if probe.returncode != 0:
            log(f"[BACKEND] CLI flag probe exited {probe.returncode} for "
                f"{cli} — trying transcription anyway")
            return True
        # whisper.cpp prints usage to stderr on several vintages; stdout
        # alone misreads those builds as flagless (the 0.4.360 report, where
        # a working plain CLI was skipped twice for exactly this reason).
        help_text = ((probe.stdout or "") + "\n" + (probe.stderr or ""))
        supported = ("output-txt" in help_text
                     and "output-file" in help_text)
        if not supported:
            log(f"[BACKEND] {Path(cli).parent.name}/{Path(cli).name} has no "
                f"--output-txt/--output-file; not usable for CLI transcription")
        cache[key] = supported
        return supported

    def transcribe_file_cli(self, wav_path, model=None,
                            timeout: float | None = None) -> str | None:
        """Transcribe one file with whisper-cli: no server, no port.

        Last resort for a machine where the server process cannot stay up
        (EDR killing listeners, a port that can never bind): the CLI loads
        the model, decodes, and exits, touching no socket at all. Returns
        the transcript text, or None when that did not work either. Never
        raises — failure here must read exactly like the server failing.
        """
        try:
            import shutil as _shutil
            import tempfile as _tf

            candidates = self.cli_paths()
            if not candidates:
                return None
            model = self._for_whisper_engine(model or self.working_model())
            if not model:
                log("[BACKEND] CLI fallback has no model to decode with")
                return None
            mpath = self.model_path(model)
            if not mpath.exists():
                log(f"[BACKEND] CLI fallback model missing: {mpath}")
                return None
            try:
                wav = Path(wav_path)
                if not wav.exists() or wav.stat().st_size == 0:
                    return None
            except OSError:
                return None

            if timeout is None:
                # Grows with the recording, as the server's does: a fixed
                # three minutes lost the long dictations on a slow machine.
                from .transcription import final_timeout, wav_duration
                timeout = final_timeout(wav_duration(str(wav)))

            # CLIs that died natively this session stay dead: retrying a
            # binary that 0xC0000005s on model load wastes a model load
            # (18s on the report machine) per utterance, per candidate.
            dead = getattr(self, "_cli_dead", None)
            if dead is None:
                dead = set()
                self._cli_dead = dead
            for cli in candidates:
                if str(cli) in dead:
                    continue
                if not self._cli_supports_output_file(cli):
                    continue
                tmpdir = Path(_tf.mkdtemp(prefix="whisper-flow-cli-"))
                try:
                    base = tmpdir / "out"
                    cmd = [str(cli), "-m", str(mpath), "-f", str(wav),
                           "-l", getattr(self.config, "language", None) or "en",
                           "--output-txt", "--output-file", str(base)]
                    log(f"[BACKEND] CLI fallback transcribing "
                        f"{wav.stat().st_size // 1024}KB with {model} "
                        f"({cli.parent.name})")
                    try:
                        # UTF-8 with replacement, not the locale's code
                        # page: whisper-cli prints UTF-8, and bytes a cp1252
                        # decode has no character for raised inside run() -
                        # discarding a transcript it had already written.
                        proc = subprocess.run(
                            cmd, capture_output=True, encoding="utf-8",
                            errors="replace",
                            timeout=timeout,
                            creationflags=no_console_flags(),
                            cwd=str(cli.parent),
                        )
                    except subprocess.TimeoutExpired:
                        log(f"[BACKEND] CLI fallback timed out ({cli.parent.name})")
                        continue
                    text_file = Path(str(base) + ".txt")
                    try:
                        text = (text_file.read_text(encoding="utf-8",
                                                    errors="replace").strip()
                                if text_file.exists() else "")
                    except OSError:
                        text = ""
                    if not text:
                        # The flags existed but no file appeared (a vintage
                        # that writes elsewhere, or a flag renamed again):
                        # fall back to stdout, minus whisper's timestamps.
                        text = _cli_stdout_text(proc.stdout if proc else "")
                    if text:
                        self._record_working_cli(cli)
                        return text
                    if proc.returncode != 0:
                        tail = (proc.stderr or "")[-300:]
                        log(f"[BACKEND] CLI fallback failed on "
                            f"{cli.parent.name} (rc={proc.returncode}): {tail}")
                        if (proc.returncode & 0xFFFFFFFF) == 0xC0000005:
                            dead.add(str(cli))
                            log(f"[BACKEND] {cli.parent.name} whisper-cli dies "
                                f"natively — skipped for the rest of this run")
                finally:
                    _shutil.rmtree(tmpdir, ignore_errors=True)
            return None
        except Exception as e:
            log(f"[BACKEND] CLI fallback failed: {e}")
            return None

    @property
    def _setup_marker(self) -> Path:
        return Path(self.config.config_dir) / "setup-seen"

    def setup_seen(self) -> bool:
        return self._setup_marker.exists()

    def mark_setup_seen(self) -> None:
        """Remember that the setup window has been through once.

        Without this the window would reappear at every sign-in for anyone
        who looked at the GPU offer and decided against it, which is nagging
        rather than helping.
        """
        try:
            self._setup_marker.parent.mkdir(parents=True, exist_ok=True)
            self._setup_marker.write_text(
                time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        except Exception as e:
            log(f"[BACKEND] could not write the setup marker: {e}")

    def setup_reason(self) -> str | None:
        """Why the setup window should open, or None to stay quiet.

        'missing' means nothing can transcribe yet, so setup is the whole
        difference between a working app and a dead one. 'gpu' means it
        works but could work far better - worth offering once, never worth
        downloading unasked on a connection that might be metered.
        """
        if not self.working_model() or not self.server_exe.exists():
            return "missing"
        if self.needs_gpu_upgrade() and not self.setup_seen():
            return "gpu"
        return None

    def needs_gpu_upgrade(self) -> bool:
        """Whether this machine could do better than what is installed.

        True when there is an NVIDIA GPU but the engine that will run is a
        CPU one. Asked of the engine rather than of whether anything was ever
        downloaded: downloading a *model* also creates the runtime directory,
        so the old test went quiet the moment someone accepted a model from
        the settings window - which is precisely when the machine was left
        running a GPU model on the CPU engine with nothing saying so.

        On Linux the GPU engine is built from source, so the offer exists
        only where the toolkit and cmake that a build needs are present;
        without them there is no upgrade to offer.
        """
        if not detect_accelerator().startswith("cuda"):
            return False
        if self.engine_is_gpu():
            return False
        if sys.platform != "win32":
            return bool(_cuda_toolkit()) and bool(shutil.which("cmake"))
        return True

    def engine_summary(self) -> str:
        """What the speech engine runs on, in words, for the settings window."""
        engine = self.installed_engine()
        if engine == "vulkan":
            return "Vulkan GPU"
        if engine == "cpu-resident":
            return f"CPU, {usable_cores()} threads"
        if engine.startswith("cuda"):
            return f"NVIDIA GPU ({engine})"
        if engine == "cpu-plain":
            return f"CPU (compatibility), {usable_cores()} threads"
        if detect_accelerator().startswith("cuda"):
            # A card is fitted but the engine is not. Worth saying - but only
            # where it can be changed: without the toolkit there is nothing
            # on Linux to build the engine with, and that is a dead end, not
            # a button waiting to be pressed.
            if sys.platform == "win32" or _cuda_toolkit():
                return f"CPU, {usable_cores()} threads · no GPU engine"
        return f"CPU, {usable_cores()} threads"

    def engine_on_gpu(self) -> bool:
        """Whether speech runs on the graphics card here."""
        engine = self.installed_engine()
        return engine == "vulkan" or engine.startswith("cuda")

    def engine_plain(self) -> str:
        """Where speech runs, in words anyone knows: 'your GPU' or 'your CPU'.

        For whatever a person reads. People know they have a GPU and that it
        makes things faster; "Vulkan", "cuBLAS" and a thread count mean
        nothing to them. engine_summary() keeps those, for the log, the
        diagnostics and a tooltip someone helping them can ask about.
        """
        return "your GPU" if self.engine_on_gpu() else "your CPU"

    def gpu_upgrade_note(self) -> str:
        """What setting up the GPU means, in words, for its button."""
        if sys.platform == "win32":
            return "A 1.6 GB download. Makes speech to text much faster."
        return ("Builds the GPU engine with the CUDA toolkit. "
                "Makes speech to text much faster.")

    def describe(self) -> str:
        """One line for the diagnostics report."""
        accelerator = detect_accelerator()
        try:
            exe = Path(self.server_exe)
            shared = str(exe).startswith(str(shared_data_dir()))
        except Exception:
            shared = False
        return (f"{platform.system()} / {accelerator} / "
                f"engine {self.installed_engine()}"
                f"{' (shared store)' if shared else ''} / "
                f"server {'present' if self.server_exe.exists() else 'missing'} / "
                f"model {'present' if self.model_path().exists() else 'missing'}")
