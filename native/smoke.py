"""Exercise the packaged worker twice: one process, one model load.

smoke.py WORKER MODEL REFERENCE.wav [--gpu] [--parakeet | --cohere] [--unicode-path]
[--isolated-dlls] [--no-flash-attention]
"""
import os
import sys
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from whisper_flow.resident import ResidentWorker


def main():
    config = SimpleNamespace(language="en", beam_size=1, best_of=2,
                             fast_encoder=False, no_speech_thold=0.6)
    exe = Path(sys.argv[1]).resolve()
    if "--isolated-dlls" in sys.argv[4:]:
        assert sys.platform == "win32"
        # Keep the runner's compiler/runtime directories out of the child's
        # search path. The helper must carry its own DLLs.
        # The Vulkan loader; the C++ runtime is linked into the helper.
        assert (exe.parent / "vulkan-1.dll").is_file(), "vulkan-1.dll"
        os.environ["PATH"] = os.pathsep.join((str(exe.parent),
                                              str(Path(os.environ["SystemRoot"]) / "System32")))
    with tempfile.TemporaryDirectory() as directory:
        model = Path(sys.argv[2]).resolve()
        if "--unicode-path" in sys.argv[4:]:
            target = Path(directory) / "café 漢字" / model.name
            target.parent.mkdir()
            shutil.copyfile(model, target)
            model = target
        worker = ResidentWorker(exe, model,
                                4, "--gpu" in sys.argv[4:], Path(directory) / "worker.log",
                                flash_attn="--no-flash-attention" not in sys.argv[4:],
                                kind=("parakeet" if "--parakeet" in sys.argv[4:] else
                                      "cohere" if "--cohere" in sys.argv[4:] else "whisper"))
        try:
            print("known-speech check:", worker.verify_reference(Path(sys.argv[3])))
            pid = worker.process.pid
            for i in range(2):
                start = time.monotonic()
                text = worker.transcribe(sys.argv[3], config)
                print(f"pass {i + 1} pid={pid} seconds={time.monotonic() - start:.3f}: {text}")
                assert "country" in text.lower() and "you" in text.lower(), text
                assert worker.process.pid == pid and worker.alive
            log = (Path(directory) / "worker.log").read_text(errors="replace")
            assert log.count("worker: loading ") == 1, log
            assert f"worker: loading {worker.kind} model" in log, log
        finally:
            worker.stop()
        assert worker.process.poll() is not None


if __name__ == "__main__":
    main()
