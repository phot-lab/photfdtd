"""Single-worker queue and persistent job metadata for the local service."""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .project import load, save, validate

ACTIVE = ("queued", "running", "paused")
JOB_ID = re.compile(r"[0-9a-f]{32}")
PAUSE_MIB = 760
RESUME_MIB = 890
RESERVE_MIB = 550
CONFIRM_SECONDS = 60


def available_mib():
    import psutil

    return psutil.virtual_memory().available // (1024 * 1024)


def trim(process):
    """Release inactive Windows working-set pages after suspending our worker."""
    if os.name == "nt":
        import ctypes as ct
        kernel = ct.windll.kernel32
        kernel.OpenProcess.restype = ct.c_void_p
        h = ct.c_void_p(kernel.OpenProcess(0x500, False, process.pid))
        if h:
            try:
                ct.windll.psapi.EmptyWorkingSet(h)
            finally:
                kernel.CloseHandle(h)


class Busy(Exception):
    """Another worker or renderer is active."""


class MemoryConfirmation(Busy):
    """A launch estimate needs explicit consent for this exact request."""

    def __init__(self, details=None):
        self.details = details
        if details is None:
            self.code = "memory_confirmation_invalid"
            super().__init__("内存确认已失效，请重新运行 / Memory confirmation expired or invalid. Run again.")
        else:
            self.code = "memory_confirmation"
            super().__init__(
                f"可用内存 {details['available_mib']} MiB，建议 {details['recommended_mib']} MiB，请确认是否继续 / "
                f"{details['available_mib']} MiB available, {details['recommended_mib']} MiB recommended. "
                "Confirm to continue.")


def check_start_memory(free):
    """An estimate override never lowers the worker recovery threshold."""
    if free < RESUME_MIB:
        raise Busy(f"可用内存 {free} MiB，至少需 {RESUME_MIB} MiB 才能启动 / "
                   f"{free} MiB available. Wait for at least {RESUME_MIB} MiB to start.")


class Jobs:
    def __init__(self, root, previous=()):
        self.root = Path(root).resolve()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.render_lock = threading.Lock()
        self.preview_lock = threading.Lock()
        self.cancelled = threading.Event()
        self.thread = None
        self.current = None
        self.pending_confirmation = None
        self.roots = (self.root, *previous)
        self.history, self.locations = self.index(self.roots)

    @staticmethod
    def index(roots):
        """Prefer the active copy. Never write to archival directories on startup."""
        history, locations = {}, {}
        for root in roots:
            try:
                if root.resolve() != root:
                    continue
                for folder in root.iterdir():
                    key = folder.name
                    if key in history or not JOB_ID.fullmatch(key):
                        continue
                    try:
                        meta = folder / "job.json"
                        if meta.resolve() != meta or not meta.is_file() or meta.stat().st_size > 256*1024:
                            continue
                        record = load(meta)
                        if record["id"] != key or not isinstance(record["created"], (int, float)):
                            continue
                        if record["status"] in ACTIVE:
                            record.update(status="failed", error="上次运行中断，请重新提交")
                        history[key], locations[key] = record, folder
                    except (ValueError, TypeError, KeyError, OSError, RecursionError):
                        continue
            except OSError:
                if root == roots[0]:
                    raise ValueError("无法读取保存目录 / Cannot read the results directory")
                continue
        return history, locations

    def folder(self, key):
        with self.lock:
            if key not in self.history or not JOB_ID.fullmatch(key):
                raise KeyError(key)
            folder = self.locations.get(key, self.root / key)
            if folder.resolve() != folder or any((folder / name).is_symlink() for name in
                    ("config.json", "result.json", "result.npz", "ports.json",
                     "analyses.json", "analyses.tmp", "analyses.lock")):
                raise KeyError(key)
            return folder

    def status(self, key):
        with self.lock:
            if key not in self.history:
                raise KeyError(key)
            return dict(self.history[key], available_mib=available_mib())

    def list(self):
        with self.lock:
            return sorted((dict(j) for j in self.history.values()),
                          key=lambda j: j["created"], reverse=True)

    def check_memory(self, scope, request, estimate, free, token=None):
        """One outstanding challenge per service. Never persist it in a project."""
        with self.lock:
            pending = self.pending_confirmation
            # A delayed retry from a different tab must not invalidate a
            # newer prompt. Consume only the matching approval under lock.
            if token is not None and (not pending or token != pending[0]):
                raise MemoryConfirmation()
            self.pending_confirmation = None
            check_start_memory(free)
            recommended = estimate + RESERVE_MIB
            if token is None and free >= recommended:
                return
            # Match the full original request. A token from a different solver,
            # active directory or estimate cannot approve a new operation.
            identity = (scope, self.root, estimate,
                        json.dumps(request, sort_keys=True, allow_nan=False, separators=(",", ":")))
            if token is not None:
                if time.monotonic() >= pending[1] or identity != pending[2]:
                    raise MemoryConfirmation()
                return
            token = uuid.uuid4().hex
            self.pending_confirmation = (token, time.monotonic()+CONFIRM_SECONDS, identity)
            raise MemoryConfirmation(dict(token=token, available_mib=free, estimated_mib=estimate,
                                          reserve_mib=RESERVE_MIB, recommended_mib=recommended,
                                          minimum_mib=RESUME_MIB, pause_mib=PAUSE_MIB,
                                          expires_in_s=CONFIRM_SECONDS))

    def start(self, config, memory_confirmation=None):
        return self._enqueue(config, validate(config), "fdtd", memory_confirmation)

    def start_smatrix(self, request, memory_confirmation=None):
        from .smatrix_job import prepare
        return self._enqueue(request, prepare(request), "smatrix", memory_confirmation)

    def _enqueue(self, request, info, scope, memory_confirmation):
        config = info["config"]
        with self.lock:
            if self.current is not None or self.render_lock.locked():
                raise Busy("已有任务正在运行，请等待或取消当前任务")
            required = info["output_mib"] + info.get("temporary_mib", 0) + 256
            if shutil.disk_usage(self.root).free < required * 2**20:
                self.pending_confirmation = None
                raise Busy(f"结果与临时文件需预留 {required} MiB 磁盘空间 / "
                           f"Reserve {required} MiB of free disk space for output and temporary files")
            free = available_mib()
            self.check_memory(scope, request, info["estimated_mib"], free, memory_confirmation)
            key = uuid.uuid4().hex
            folder = self.root / key
            folder.mkdir(mode=0o700)
            record = dict(id=key, name=config["name"], created=time.time(),
                          status="queued", step=0, steps=config["steps"], elapsed_s=0.0,
                          min_available_mib=free, pause_count=0,
                          backend=config["backend"], error=None, estimated_mib=info["estimated_mib"],
                          initial_available_mib=free, memory_confirmed=memory_confirmation is not None)
            if scope == "smatrix":
                count = len(info["spec"]["ports"])
                record.update(kind=scope, ports=count, steps=config["steps"]*count,
                              name="S · "+config["name"])
                save(folder / "ports.json", info["spec"])
            save(folder / "config.json", config)
            save(folder / "job.json", record)
            self.current = key
            self.history[key] = record
            self.locations[key] = folder
            self.cancelled.clear()
            self.thread = threading.Thread(target=self._run, args=(record, folder), daemon=True)
            self.thread.start()
            return self.status(key)

    def cancel(self, key):
        with self.lock:
            if self.current == key:
                self.cancelled.set()
            return self.status(key)

    def close(self):
        self.cancelled.set()
        if self.thread:
            self.thread.join()

    def _run(self, record, folder):
        import psutil

        start = time.monotonic()
        terminal, error = "failed", None
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        module = "smatrix_job" if record.get("kind") == "smatrix" else "worker"
        cmd = [sys.executable, "-m", "photfdtd.gui."+module, str(folder)]
        try:
            # RAM can fall between admission and thread startup. Do not import
            # a fresh numerical stack while we should already be suspended.
            while not self.cancelled.is_set():
                free = available_mib()
                with self.lock:
                    record["min_available_mib"] = min(record["min_available_mib"], free)
                    if free >= RESUME_MIB:
                        break
                    if record.get("status") != "paused":
                        record["pause_count"] += 1
                    record.update(status="paused", elapsed_s=round(time.monotonic()-start, 3))
                self.cancelled.wait(.05)
            if self.cancelled.is_set():
                return
            with (folder / "worker.log").open("wb") as log:
                child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    process = psutil.Process(child.pid)
                    paused = False
                    last = 0
                    with self.lock:
                        record["status"] = "running"
                    while child.poll() is None and not self.cancelled.is_set():
                        free = available_mib()
                        if free < record["min_available_mib"]:
                            with self.lock:
                                record["min_available_mib"] = free
                        if not paused and free < PAUSE_MIB:
                            process.suspend()
                            paused = True
                            with self.lock:
                                record["pause_count"] += 1
                            trim(process)
                        elif paused and free >= RESUME_MIB:
                            process.resume()
                            paused = False
                        now = time.monotonic()
                        if now - last >= .1:
                            last = now
                            try:
                                step = load(folder / "progress.json")
                            except (OSError, ValueError):
                                step = record["step"]
                            with self.lock:
                                record.update(status="paused" if paused else "running",
                                              step=step, elapsed_s=round(now - start, 3))
                        self.cancelled.wait(.01)
                except psutil.NoSuchProcess:
                    pass
                finally:
                    if child.poll() is None:
                        child.kill()
                    code = child.wait()
            if not code and (folder / "result.json").exists() and (folder / "result.npz").exists():
                terminal = "completed"
            elif (folder / "error.json").exists():
                error = load(folder / "error.json")
            else:
                error = f"求解进程退出，返回码 {code}。请检查后端可用性与内存余量。"
        except Exception as exc:
            error = str(exc)[:500]
        finally:
            with self.lock:
                if self.cancelled.is_set():
                    terminal, error = "cancelled", None
                record.update(status=terminal, elapsed_s=round(time.monotonic() - start, 3), error=error)
                self.current = None
                if terminal == "completed":
                    record["step"] = record["steps"]
                else:
                    for name in ("result.npz", "result.json", "result.tmp"):
                        try:
                            (folder / name).unlink()
                        except FileNotFoundError:
                            pass
                save(folder / "job.json", record)
