"""Local result directories. Changing the destination never moves or deletes jobs."""
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

from .._paths import default_root, read_settings
from .jobs import Busy, JOB_ID, available_mib

_MIN_MIB = 256
_INVALID = "请输入有效的本机绝对路径，请勿使用网络路径或链接 / Enter an absolute local path without links or network shares"
_NO_ACCESS = "无法访问目录，请检查路径和权限 / Cannot access this folder. Check its path and permissions"


def _drives():
    if os.name != "nt":
        return [Path("/")]
    import ctypes
    mask = ctypes.windll.kernel32.GetLogicalDrives()
    return [Path(chr(65+i) + ":/") for i in range(26) if mask & (1 << i)
            and ctypes.windll.kernel32.GetDriveTypeW(chr(65+i) + ":\\") in (2, 3)]


def _link(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _local(text, destination=True):
    if (not isinstance(text, str) or not text or text != text.strip() or len(text) > 4096
            or any(not c.isprintable() for c in text) or text.startswith(("//", "\\\\"))):
        raise ValueError(_INVALID)
    path = Path(text)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(_INVALID)
    if os.name == "nt":
        if (Path(path.anchor) not in _drives() or any(
                p.endswith((" ", ".")) or any(c in p for c in '<>:"|?*')
                or (os.path.isreserved(p) if hasattr(os.path, "isreserved") else Path(p).is_reserved())
                for p in path.parts[1:])):
            raise ValueError(_INVALID)
    if destination and (path == path.parent or any(JOB_ID.fullmatch(p) for p in path.parts)):
        raise ValueError("请指定独立子目录，不要使用磁盘根目录或任务目录 / Choose a subfolder outside a job directory")
    for parent in (*reversed(path.parents), path):
        if _link(parent):
            raise ValueError(_INVALID)
    return path


def _writable(text):
    try:
        path = _local(text)
        existing = path
        while not existing.exists() and existing != existing.parent:
            existing = existing.parent
        if not existing.is_dir() or any(_link(child) or (child.exists() and not child.is_dir())
                                        for child in (path/"modes", path/"python")):
            raise ValueError(_NO_ACCESS)
        if shutil.disk_usage(existing).free < _MIN_MIB * 2**20:
            raise ValueError("保存目录至少需要 256 MiB 可用空间 / At least 256 MiB of disk space is required")
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        _local(str(path))
        with tempfile.TemporaryFile(dir=path) as check:
            check.write(b"photfdtd")
            check.flush()
        return path
    except OSError as exc:
        raise ValueError(_NO_ACCESS) from exc


def browse(text):
    """Expose directories only, never file contents, network drives or junctions."""
    try:
        path = _local(text, destination=False)
        if not path.is_dir():
            raise ValueError(_NO_ACCESS)
        entries = []
        with os.scandir(path) as children:
            for child in children:
                if (child.name.startswith(".") or JOB_ID.fullmatch(child.name)
                        or not child.name.isprintable()):
                    continue
                try:
                    if not child.is_dir(follow_symlinks=False) or _link(Path(child.path)):
                        continue
                except OSError:
                    continue
                entries.append(child.name)
                if len(entries) > 500:
                    break
        return dict(path=str(path), parent=str(path.parent) if path != path.parent else None,
                    roots=[str(d) for d in _drives()], home=str(Path.home()),
                    directories=sorted(entries[:500], key=str.casefold), limited=len(entries) > 500,
                    free_mib=shutil.disk_usage(path).free // 2**20)
    except OSError as exc:
        raise ValueError(_NO_ACCESS) from exc


def _save(file, roots):
    raw = json.dumps({"path": str(roots[0]), "history": list(map(str, roots[1:]))},
                     ensure_ascii=False).encode("utf-8")
    if len(raw) > 256*1024:
        raise ValueError("历史路径列表过长 / Directory history is too large")
    tmp = None
    try:
        file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, file)
    except OSError as exc:
        raise ValueError("无法保存目录设置，请检查用户目录权限 / Cannot save preferences. Check your home folder permissions") from exc
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


class Storage:
    def __init__(self, root=None, settings_path=None):
        self.file = Path(settings_path) if settings_path else Path.home()/".photfdtd"/"gui-settings.json"
        self.default = default_root()
        env = os.environ.get("PHOTFDTD_DATA_DIR")
        self.override = "cli" if root is not None else ("env" if env else None)
        self.warning = False
        if self.override:
            # Explicit working directories isolate test projects and command-line sessions.
            active = Path(root if root is not None else env).expanduser().absolute()
            self.roots = (_writable(str(active)),)
            return
        saved = read_settings(self.file)
        try:
            active = _writable(saved.get("path", str(self.default)))
        except ValueError:
            if "path" not in saved:
                raise
            self.warning = True
            active = _writable(str(self.default))
        roots = [active]
        legacy = Path.home()/".photfdtd"/"gui"
        for text in [*saved.get("history", []), str(legacy) if not settings_path else None]:
            try:
                old = _local(text)
                if old not in roots and old.is_dir():
                    roots.append(old)
            except (ValueError, OSError):
                continue
        self.roots = tuple(roots)

    def state(self, jobs):
        with jobs.lock:
            try:
                free = shutil.disk_usage(jobs.root).free // 2**20
            except OSError:
                # Keep the settings dialog usable after a drive is disconnected.
                free = None
            return dict(path=str(jobs.root), default_path=str(self.default),
                        free_mib=free,
                        override=self.override, warning=self.warning,
                        history=list(map(str, jobs.roots[1:])))

    def switch(self, jobs, path, previous):
        if self.override:
            raise Busy("启动参数已锁定保存目录 / A startup override locks the results directory")
        if not jobs.render_lock.acquire(blocking=False):
            raise Busy("请等待计算或导出完成 / Wait for computation or export to finish")
        try:
            with jobs.lock:
                if jobs.current is not None:
                    raise Busy("任务执行期间无法切换目录 / Wait for the active job to finish")
                if previous != str(jobs.root):
                    raise Busy("目录已变更，请重新打开设置 / Directory changed. Reopen settings")
                if available_mib() < 650:
                    raise Busy("内存余量不足 / Insufficient available memory")
                target = _writable(path)
                roots = (target, *(p for p in jobs.roots if p != target))
                history, locations = jobs.index(roots)
                _save(self.file, roots)
                jobs.root, jobs.roots = target, roots
                jobs.pending_confirmation = None
                jobs.history, jobs.locations = history, locations
                self.roots = roots
                self.warning = False
                return self.state(jobs)
        finally:
            jobs.render_lock.release()
