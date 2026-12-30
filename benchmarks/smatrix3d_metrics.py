"""Compare guarded S-matrix experiments, exported files and discrete port dispersion."""
import argparse
import ast
import cmath
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import materials
from photfdtd.gui.smatrix3d import port_mode
from photfdtd.gui.smatrix_sections import Sections


def dat_matrix(path,r):
    rows=iter(path.read_text(encoding="utf-8").splitlines())
    ports=[p["name"] for p in r["spec"]["ports"]]
    hz=r["frequency_hz"]
    arr=np.full((len(hz),len(ports),len(ports)),complex(np.nan))
    for row in rows:
        if row.startswith("["):
            continue
        out,mode,mo,inc,mi,kind=ast.literal_eval(row)
        count,cols=ast.literal_eval(next(rows))
        assert (mode,mo,mi,kind,count,cols)==("mode 1",1,1,"transmission",len(hz),3)
        for i in range(count):
            f,mag,phase=map(float,next(rows).split())
            assert f==hz[i]
            arr[i,ports.index(out),ports.index(inc)]=cmath.rect(mag,phase)
    return arr


def maxabs(x):
    return float(np.max(np.abs(x)))


def check(folder):
    results={}
    matrices={}
    betas={}
    metrics={}
    jobs=[json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("jobs/*/job.json")]
    for path in sorted(folder.glob("*.dat")):
        name=path.stem
        r=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        c=r["config"]
        s=np.array(r["real"])+1j*np.array(r["imag"])
        results[name],matrices[name]=r,s
        err=maxabs(s-dat_matrix(path,r))
        assert err<1e-12
        job=next(j for j in reversed(sorted(jobs,key=lambda j:j["created"])) if j["name"]=="S · "+name and j["status"]=="completed")
        with np.load(folder/"jobs"/job["id"]/"result.npz") as z:
            np.testing.assert_array_equal(s,z["S"])
        with path.with_suffix(".csv").open(encoding="utf-8") as csvfile:
            for row in csv.DictReader(csvfile):
                i=r["frequency_hz"].index(float(row["frequency_hz"]))
                reference=s[i,int(row["output"])-1,int(row["input"])-1]
                assert complex(float(row["real"]),float(row["imag"]))==reference
        values=dict(dat_complex_error=err,min_available_mib=job["min_available_mib"],
                    max_sigma=max(r["sigma_max"]),max_reciprocity=max(r["reciprocity_error"]),
                    max_window=max(r["window_error"]),center_power=np.abs(s[len(s)//2])**2)
        values["center_power"]=values["center_power"].tolist()
        if c["shape"][2]>1:
            left,right=r["spec"]["ports"]
            n=Sections(c).at(left["x"])[left["y0"]:left["y1"],left["z0"]:left["z1"]]
            dx=c["spacing_nm"]*1e-9
            dt=materials._time_step(c)
            beta=np.array([port_mode(n*n,dx,dt,wl*1e-9)[2] for wl in r["wavelength_nm"]])
            betas[name]=beta
            if not name.startswith("step"):
                through=s[:,[1,0],[0,1]]
                expected=np.exp(1j*beta*(right["x"]-left["x"]))
                values.update(max_phase_error_rad=maxabs(np.angle(through/expected[:,None])),
                              max_power_error=maxabs(abs(through)**2-1),
                              max_reflection=maxabs(s[:,[0,1],[0,1]]))
        metrics[name]=values
    for a,b in (("straight","shift"),("step","step_shift")):
        if b not in matrices:
            continue
        shift=results[b]["spec"]["ports"][0]["x"]-results[a]["spec"]["ports"][0]["x"]
        d=np.exp(-1j*betas[a]*shift)
        factors=np.ones(matrices[a].shape,complex)
        factors[:,0,:]*=d[:,None]
        factors[:,:,0]*=d[:,None]
        mismatch=matrices[b]-matrices[a]*factors
        metrics[b]["max_reference_shift_complex_error"]=maxabs(mismatch)
        metrics[b]["max_reflection_shift_complex_error"]=maxabs(mismatch[:,0,0])
    for a,b in (("straight","long"),("straight","fine"),("fine","finer")):
        if b in matrices:
            metrics[b]["max_difference_from_"+a]=maxabs(matrices[b]-matrices[a])
            metrics[b]["max_through_phase_change_from_"+a]=maxabs(np.angle(matrices[b][:,1,0]/matrices[a][:,1,0]))
    return metrics


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    print(json.dumps(check(args.folder),indent=2))
