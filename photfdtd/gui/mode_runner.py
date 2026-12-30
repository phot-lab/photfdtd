"""Guarded standalone section mode solver."""
from pathlib import Path
import sys

from .pcf_runner import guarded
from .project import load, save


def run(payload, cancel, *, admission=None):
    from .mode_solver import validate
    params = validate(payload)
    return guarded("photfdtd.gui.mode_runner", dict(config=params["config"], params=params["params"]),
                   params["estimated_mib"], cancel, admission=admission)


if __name__ == "__main__":
    from .mode_solver import solve
    folder = Path(sys.argv[1])
    try:
        result = solve(load(folder / "input.json"))
    except Exception as exc:
        result = {"error": str(exc)[:400]}
    save(folder / "output.json", result)
