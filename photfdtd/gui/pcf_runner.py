"""Run the fiber eigenproblem in isolation with the same RAM guard as FDTD."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .jobs import Busy, PAUSE_MIB, RESUME_MIB, RESERVE_MIB, available_mib, check_start_memory, trim
from .project import load, save


def run(params, cancel, *, admission=None):
    from .pcf import validate

    info = validate(params)
    return guarded("photfdtd.gui.pcf_runner", info["config"], info["estimated_mib"], cancel,
                   admission=admission)


def guarded(module, payload, estimate, cancel, *, admission=None):
    """Run a trusted, fixed solver module in a monitored subprocess."""
    import psutil
    free = available_mib()
    if admission is not None:
        admission(estimate, free)
    elif free < estimate + RESERVE_MIB:
        raise Busy(f"可用内存 {free} MiB，模态计算需预留 {estimate + RESERVE_MIB} MiB / "
                   f"{free} MiB available. This mode solve needs {estimate + RESERVE_MIB} MiB free.")
    check_start_memory(free)
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with TemporaryDirectory(prefix="photfdtd-mode-") as directory:
        folder = Path(directory)
        save(folder / "input.json", payload)
        command = [sys.executable, "-m", module, directory]
        check_start_memory(available_mib())
        if cancel.is_set():
            raise Busy("模态计算已取消 / Mode solve cancelled")
        with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as child:
            paused = False
            try:
                process = psutil.Process(child.pid)
                while child.poll() is None:
                    if cancel.is_set():
                        raise Busy("模态计算已取消 / Mode solve cancelled")
                    free = available_mib()
                    if not paused and free < PAUSE_MIB:
                        process.suspend()
                        paused = True
                        trim(process)
                    elif paused and free >= RESUME_MIB:
                        process.resume()
                        paused = False
                    cancel.wait(.01)
            except psutil.NoSuchProcess:
                pass
            finally:
                if child.poll() is None:
                    child.kill()
        if child.returncode or not (folder / "output.json").exists():
            raise RuntimeError("模态求解进程异常退出 / Mode solver process failed")
        result = load(folder / "output.json")
        if "error" in result:
            raise ValueError(result["error"])
        return result


if __name__ == "__main__":
    from .pcf import solve

    root = Path(sys.argv[1])
    try:
        output = solve(load(root / "input.json"))
    except Exception as exc:
        output = {"error": str(exc)[:300]}
    save(root / "output.json", output)
