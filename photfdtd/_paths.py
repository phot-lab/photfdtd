"""Resolve the workbench and Python result directories without importing the GUI."""

import json
import os
import stat
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp


def default_root():
    """Return the platform default without creating a directory."""
    if os.name == "nt":
        from ctypes import windll
        # Do not probe mapped shares or spin up optical drives.
        if windll.kernel32.GetDriveTypeW("D:\\") in (2, 3) and Path("D:/").is_dir():
            return Path("D:/photfdtd/gui")
    return Path.home() / ".photfdtd" / "gui"


def read_settings(file):
    """Read only a small, regular preference file, never a link or reparse point."""
    try:
        info = file.lstat()
        if not stat.S_ISREG(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            return {}
        with file.open("rb") as stream:
            raw = stream.read(256*1024 + 1)
        if len(raw) <= 256*1024:
            saved = json.loads(raw.decode("utf-8-sig"))
            if isinstance(saved, dict) and isinstance(saved.get("history", []), list):
                return saved
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def results_root():
    """A process override takes precedence over the workbench preference."""
    override = os.environ.get("PHOTFDTD_DATA_DIR")
    if override:
        return Path(override).expanduser().absolute()
    settings = Path.home() / ".photfdtd" / "gui-settings.json"
    value = read_settings(settings).get("path")
    if (isinstance(value, str) and value.isprintable() and len(value) <= 4096
            and not value.startswith(("//", "\\\\")) and ".." not in Path(value).parts
            and Path(value).is_absolute() and Path(value).parent != Path(value)):
        return Path(value)
    return default_root()


def new_output_dir(kind):
    """Create a unique run directory outside both GUI history namespaces."""
    parent = results_root() / "python"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return mkdtemp(prefix=f"{kind}_{stamp}_", dir=os.fspath(parent))
