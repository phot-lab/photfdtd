"""Run the GUI film worker for both dimensions and check exact stored replay."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import examples, project, recordings, worker, analysis


def discrete_reflection(config, wavelengths, dt):
    """Backward recurrence for a 1D Yee lattice. No FDTD fields are used."""
    n = analysis.indices(config)[:,0]
    courant = 299792458*dt*1.e9/config["spacing_nm"]
    u = 2/courant*np.sin(np.pi*299792458*dt*1.e9/np.asarray(wavelengths))
    forward = np.exp(-2j*np.arcsin(.5*n[0]*u))
    # Ratio E[j+1]/E[j] at the semi-infinite outgoing termination.
    ratio = np.exp(-2j*np.arcsin(.5*n[-1]*u))
    for refractive_index in n[-2:0:-1]:
        ratio = 1./(2.-(u*refractive_index)**2-ratio)
    return abs((forward-ratio)/(ratio-forward.conj()))**2


def check(folder, kind, dim, backend, reuse):
    case = folder / (kind+str(dim))
    cfg = examples.example(kind, dimension=dim)
    cfg["backend"] = backend
    if not reuse:
        case.mkdir(parents=True)
        project.save(case / "config.json", cfg)
        worker.solve(case)
    result = project.load(case / "result.json")
    assert project.validate(cfg)["config"] == result["config"]
    out = result["optics"]
    curve = np.asarray(out["R"])
    replay = recordings.recalculate(case / "result.npz",
                                   dict(kind="rt", reflection=0, transmission=1))
    spread = {}
    with np.load(case / "result.npz") as a:
        for name in ("E", "H"):
            field = a[name]
            spread[name] = float(np.max(abs(field-field[:, :1, :1])) / np.max(abs(field)))
    discrete = discrete_reflection(cfg,out["wavelength_nm"],result["dt_s"])
    row = dict(discrete_R=discrete.tolist(),discrete_error=np.max(abs(discrete-curve)),
               shape=cfg["shape"],steps=cfg["steps"],spacing_nm=cfg["spacing_nm"],
               dt_fs=result["dt_s"]*1e15,backend=backend,
               wavelength_nm=out["wavelength_nm"],R=out["R"],T=out["T"],
               R_1550=curve[out["wavelength_nm"].index(1550)],theory_R=out["theory_R"],
               balance_error=out["max_balance_error"],window_delta=out["max_window_delta"],
               stable=out["stable"],TMM_error=np.max(abs(curve-out["theory_R"])),
               transverse_spread=spread,replay_error=np.max(abs(curve-replay["R"])))
    assert row["stable"] and row["balance_error"] < .001
    assert row["TMM_error"] < .01 and row["replay_error"] < 1.e-8
    assert max(spread.values()) < 1.e-8
    return row


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--backend",default="torch.cuda.float64")
    parser.add_argument("--reuse",action="store_true")
    args = parser.parse_args()
    for kind in ("tff","grating"):
        data = {str(d):check(args.folder,kind,d,args.backend,args.reuse) for d in (2,3)}
        assert data["2"]["wavelength_nm"] == data["3"]["wavelength_nm"]
        diff = {k:np.max(abs(np.asarray(data["2"][k])-data["3"][k])) for k in ("R","T")}
        predicted = np.asarray(data["3"]["discrete_R"])-data["2"]["discrete_R"]
        diff["predicted_delta_R"] = float(np.max(abs(predicted)))
        diff["unexplained_R"] = float(np.max(abs(np.asarray(data["3"]["R"])-data["2"]["R"]-predicted)))
        print(kind,"temporal dispersion",diff,flush=True)
        assert diff["unexplained_R"] < 1.e-4
        print(kind, "max 2D-3D difference", diff, flush=True)
        project.save(args.folder / (kind+".json"), dict(curves=data, max_difference=diff))


if __name__=="__main__":
    main()
