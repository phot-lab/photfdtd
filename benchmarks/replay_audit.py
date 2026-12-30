"""Run one FDTD job per family. Re-evaluate its archived data with stepping disabled."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.analysis_audit import sample
from photfdtd.gui import plots, project, recordings, worker


def case(kind, backend):
    source = {"rt": "ar", "ports": "splitter", "focus": "lens"}[kind]
    config = sample(source, backend)
    original = config.pop("analysis")
    config["capture"] = {"kind":kind}
    if kind == "rt":
        for x in (103, 274):
            config["detectors"].append(dict(name=f"Probe {x}",position=[x,12,0],component="Ey"))
        alternative = dict(original, reflection=2, transmission=3, min_nm=1300, max_nm=1800, samples=101)
        missing = dict(original, reference_keep=[0])
    elif kind == "ports":
        config["detectors"].pop(0)
        original.update(input=-1, outputs=[0,1])
        alternative = dict(original, outputs=[1],directions=[1])
        missing = dict(kind="rt",reflection=0,transmission=1)
    else:
        alternative = dict(original, plane_x=145)
        del alternative["plane"]
        missing = dict(original, reference_keep=[0])
    return config, original, alternative, missing


def checksum(path):
    h = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda:file.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def check(folder, kind, backend):
    cfg, first, second, missing = case(kind, backend)
    info = project.validate(cfg)
    folder.mkdir(parents=True, exist_ok=False)
    project.save(folder/"config.json",info["config"])
    counts=[]
    original = worker.setup
    def instrument(config):
        grid = original(config)
        i = len(counts)
        counts.append(0)
        step = grid.step
        def counted():
            counts[i] += 1
            return step()
        grid.step = counted
        return grid
    begin = perf_counter()
    with patch.object(worker,"setup",instrument):
        worker.solve(folder)
    elapsed = perf_counter()-begin
    assert counts == [cfg["steps"]] * (1 if kind=="ports" else 2),counts
    file = folder/"result.npz"
    baseline = checksum(file)
    meta = project.load(folder/"result.json")
    with np.load(file,allow_pickle=False) as store:
        assert json.loads(store["capture"].item()) == meta["capture"]
        assert "optics" not in store and "optics" not in meta
    specs = [first,second,dict(kind="trace",component="Ey",detector=0),
             dict(kind="spectrum",component="Ey",detector=0),dict(kind="phase",component="Ey",detector=0),
             dict(kind="profile",component="Ey",axis="x",position=cfg["detectors"][0]["position"])]
    summary = dict(kind=kind,backend=backend,steps=counts,solve_s=elapsed,
                   estimated_mib=info["estimated_mib"],actual_bytes=file.stat().st_size,medians_ms=[])
    with patch.object(worker,"setup",side_effect=AssertionError("unexpected live grid")), \
            patch.object(worker,"solve",side_effect=AssertionError("unexpected FDTD")):
        for i, spec in enumerate(specs):
            times=[]
            for _ in range(5):
                tic=perf_counter()
                result=recordings.recalculate(file,spec)
                times.append(1000*(perf_counter()-tic))
            summary["medians_ms"].append(round(median(times),3))
            project.save(folder/f"{i}.json",dict(analysis=spec,optics=result))
            (folder/f"{i}.csv").write_bytes(plots.export_data(
                file,format="csv",kind="optics",optics=result))
            (folder/f"{i}.svg").write_bytes(plots.render_plot(
                file,format="svg",kind="optics",optics=result,lang="zh",dpi=120))
            if i<2:
                if kind=="focus":
                    values=[result[field] for field in ("peak_nm","plane_nm","width_nm")]
                else:
                    k=result["wavelength_nm"].index(1550.)
                    values=[result["R"][k],result["T"][k]]
                summary[f"measurement_{i}"]=values
        try:
            recordings.recalculate(file,missing)
        except recordings.MissingData:
            pass
        else:
            raise AssertionError("Unrecorded request silently accepted")
    assert baseline==checksum(file)
    summary["sha256"]=baseline
    project.save(folder/"audit.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("kinds",nargs="+", choices=("rt","focus","ports"))
    parser.add_argument("--backend",default="numpy")
    args=parser.parse_args()
    for k in args.kinds:
        check(args.output/k,k,args.backend)
