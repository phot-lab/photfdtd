"""Per-run, independently editable analysis recipes. Raw results are immutable."""
import math
import os
from contextlib import contextmanager
from uuid import uuid4

from .jobs import Busy, available_mib
from .project import dumps, load, save

_KINDS = ("trace", "spectrum", "phase", "profile", "rt", "focus", "ports")


class IncompleteRecording(ValueError):
    """Missing samples can be recovered only by a new run."""


@contextmanager
def _writer(folder):
    # A second loopback server on another port can open the same data root.
    # Serialize its revision check and replacement too. Locks expire on exit.
    with (folder / "analyses.lock").open("ab") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise Busy("分析列表正由其他窗口保存 / Another client is saving these analyses") from exc
        yield


def _check(ok):
    if not ok:
        raise ValueError("分析参数无效，请检查类型、范围和编号 / Invalid analysis parameters, ranges or indices")


def _analysis_config(folder):
    """Profile positions index the saved fields, not the editable design."""
    config = load(folder / "config.json")
    if config.get("mesh_regions"):
        import numpy as np
        from .plots import _config
        with np.load(folder / "result.npz", allow_pickle=False) as archive:
            return _config(archive)
    return config


def _spec(a, c):
    """Validate the recipe structure independently of what this run recorded."""
    _check(isinstance(a, dict) and a.get("kind") in _KINDS)
    k = a["kind"]
    def index(v, n, lo=0):
        _check(type(v) is int and lo <= v < n)

    def scalar(v):
        _check(type(v) in (int, float) and math.isfinite(v) and v >= 0)

    def probe(v, lo=0):
        index(v, len(c["detectors"]), lo)

    keys = {"kind"}
    if k in ("trace", "spectrum", "phase", "profile"):
        keys.add("component")
        _check(a.get("component") in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz", "|E|", "|H|", "I"))
        if k == "profile":
            keys.update(("axis", "position"))
            _check(a.get("axis") in ("x", "y", "z"))
            _check(isinstance(a.get("position"), list) and len(a["position"]) == 3)
            for v, n in zip(a["position"], c["shape"]):
                index(v, n)
        else:
            keys.add("detector")
            probe(a.get("detector"))
            for pair in (("t_min_fs", "t_max_fs"), ("f_min_thz", "f_max_thz")):
                if k == "trace" and pair[0].startswith("f"):
                    continue
                keys.update(pair)
                for field in pair:
                    if field in a:
                        scalar(a[field])
                if all(field in a for field in pair):
                    _check(a[pair[0]] <= a[pair[1]])
    if k in ("rt", "focus") and "reference_keep" in a:
        keys.add("reference_keep")
        _check(isinstance(a["reference_keep"], list))
        for i in a["reference_keep"]:
            index(i, len(c["objects"]))
        _check(len(set(a["reference_keep"])) == len(a["reference_keep"]))
    if k == "rt":
        keys.update(("reflection", "transmission"))
        probe(a.get("reflection"))
        probe(a.get("transmission"))
        _check(a["reflection"] != a["transmission"])
    elif k == "focus":
        keys.update(("plane", "plane_x", "axis_y", "exit_x", "focus_nm"))
        _check(("plane" in a) != ("plane_x" in a))
        if "plane_x" in a:
            index(a["plane_x"], c["shape"][0])
        else:
            probe(a["plane"])
        index(a.get("axis_y"), c["shape"][1])
        index(a.get("exit_x"), c["shape"][0])
        scalar(a.get("focus_nm"))
    elif k == "ports":
        keys.update(("input", "outputs", "directions"))
        probe(a.get("input"), -1)
        ports, directions = a.get("outputs"), a.get("directions")
        _check(isinstance(ports, list) and isinstance(directions, list)
               and 1 <= len(ports) == len(directions) <= 8)
        for i, sign in zip(ports, directions):
            probe(i)
            _check(type(sign) is int and sign in (-1, 1))
        _check(len({a["input"], *ports}) == 1+len(ports))
    band = {"min_nm", "max_nm", "samples"}
    if k in ("rt", "ports") and band.intersection(a):
        keys.update(band)
        scalar(a.get("min_nm"))
        scalar(a.get("max_nm"))
        index(a.get("samples"), 402, 2)
        _check(0 < a["min_nm"] < a["max_nm"])
    _check(set(a) <= keys)
    return a


def _read(folder):
    path = folder / "analyses.json"
    if path.is_file():
        if available_mib() < 650 + 12 * path.stat().st_size / 2**20:
            raise Busy("分析列表内存不足 / Insufficient memory for the analysis list")
        return load(path)
    # An old run already has one computed result. Seed an editable recipe
    # without running postprocessing or replacing its recorded spectrum.
    config = load(folder / "config.json")
    spec = config.get("analysis")
    if not spec and config.get("optical"):
        from .analysis import suggest
        kind = {"fwg": "focus", "ring": "ports"}.get(config["optical"], "rt")
        spec = suggest(config, kind)
        if kind == "ports":
            spec.update(input=-1, outputs=[0, 1], directions=[1, -1])
    rows = []
    if spec:
        rows.append(dict(id="recorded", name="Original", analysis=spec, original=True))
    return dict(revision=0, analyses=rows)


def _find(state, key):
    return next((row for row in state["analyses"] if row["id"] == key), None)


def _revision(state, value):
    _check(type(value) is int)
    if state["revision"] != value:
        raise Busy("分析列表已更新，请刷新后重试 / Analysis list changed. Refresh and retry.")


def recipes(folder, body=None):
    """Load a snapshot or update it under a process-independent write lock."""
    if body is None:
        return _read(folder)
    with _writer(folder):
        return _update(folder, body)


def _update(folder, body):
    state = _read(folder)
    _check(isinstance(body, dict) and not set(body)-{"action", "revision", "id", "name", "analysis"})
    _revision(state, body.get("revision"))
    action = body.get("action")
    _check(action in ("create", "update", "duplicate", "delete"))
    rows = state["analyses"]
    if action == "create":
        row = dict(id=uuid4().hex)
        rows.append(row)
    else:
        row = _find(state, body.get("id"))
        if row is None:
            raise KeyError
    if action == "delete":
        idx = rows.index(row)
        rows.remove(row)
        selected = rows[min(idx, len(rows)-1)]["id"] if rows else None
    else:
        if action == "duplicate":
            row = dict(row, id=uuid4().hex, name=row["name"][:76]+" (2)")
            rows.append(row)
        name = body.get("name", row.get("name"))
        _check(isinstance(name, str) and name.isprintable() and 0 < len(name) <= 80 and name.strip())
        row["name"] = name.strip()
        if "analysis" in body and row.get("analysis") != body["analysis"]:
            row["analysis"] = _spec(body["analysis"], _analysis_config(folder))
            row.pop("original", None)
        _check("analysis" in row)
        selected = row["id"]
    state["revision"] += 1
    save(folder / "analyses.json", state)
    return dict(state, selected=selected)


def replay(folder, body, server):
    """Replay one recipe while holding the same lock as plot rendering."""
    _check(isinstance(body, dict) and not set(body)-{"analysis", "id", "revision"}
           and ("analysis" in body) != ("id" in body))
    original = False
    if "id" in body:
        state = _read(folder)
        if "revision" in body:
            _revision(state, body["revision"])
        item = _find(state, body["id"])
        if item is None:
            raise KeyError
        original = item.get("original", False)
        spec = item["analysis"]
    else:
        spec = _spec(body["analysis"], _analysis_config(folder))
    # Only the latest evaluated curve is retained, never the underlying fields.
    # Both preview and CSV therefore reuse the same numerical samples.
    key = (folder, original, dumps(spec))
    if server.last_analysis and server.last_analysis[0] == key:
        return server.last_analysis[1]
    server.last_analysis = None
    if original:
        path = folder / "result.json"
        if available_mib() < 650 + 10 * path.stat().st_size / 2**20:
            raise Busy("可用内存不足 / Not enough memory for this result")
        result = load(path)["optics"]
    else:
        from .recordings import estimate_mib, recalculate, MissingData
        path = folder / "result.npz"
        try:
            if available_mib() < 650 + estimate_mib(path, spec):
                raise Busy("分析内存余量不足 / Insufficient free memory for this analysis")
            result = recalculate(path, spec)
        except MissingData as exc:
            raise IncompleteRecording(str(exc)) from exc
    if len(result.get("x", [])) <= 8192:
        server.last_analysis = key, result
    return result
