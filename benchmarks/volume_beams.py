"""Finite-aperture paired CW profiles and blank-reference diagnostics."""
import gc
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import examples, project, worker, optics


def one(config):
    gc.collect()
    # Select a full physical measurement from the actual GUI probe traces.
    g = worker.setup(config)
    n = config["steps"]
    dx = config["spacing_nm"]
    source = config["sources"][0]
    period = source["wavelength_nm"]*1e-9/(299792458*g.time_step)
    length = round(4*period)
    probes = []
    for probe in config["detectors"]:
        r = tuple(slice(x,x+w) for x,w in zip(probe["position"],probe["size"]))
        e = g.E[r+(1,)].squeeze()
        probes.append((e,e.new_empty(2*length,len(e))))
    out_x = config["detectors"][0]["position"][0]
    p = config["pml"]
    e = g.E[out_x,p:-p,p:-p,1:]
    left = g.H[out_x-1,p:-p,p:-p,1:]
    right = g.H[out_x,p:-p,p:-p,1:]
    total = e.new_zeros(2,*e.shape[:-1])
    for i in range(n):
        g.step()
        q = i-n+2*length
        if q >= 0:
            for values,raw in probes:
                raw[q] = values
            h = .5*(left+right)
            total[q//length] += e[...,0]*h[...,1]-e[...,1]*h[...,0]
    weights = optics._phase(length,period,True)
    result=[]
    for k in range(2):
        sel = slice(k*length,(k+1)*length)
        y,z,x = [abs(weights @ worker.host(raw[sel]))**2 for _,raw in probes]
        result.append(dict(y=y,z=z,x=x,
            Y_nm=optics._fwhm(y,dx),Z_nm=optics._fwhm(z,dx),
            center=y[len(y)//2],peak_y=int(np.argmax(y)-len(y)//2),
            focal_nm=dx*int(np.argmax(x)),
            flux=float(total[k].sum().item())/(length*np.cos(np.pi/period))))
    return result


def run(name,folder):
    cfg=project.validate(dict(examples.example(name,dimension=3),backend="torch.cuda.float32"))["config"]
    blank=one(dict(cfg,objects=[]))
    sample=one(cfg)
    measurements=[]
    for a,b in zip(sample,blank):
        measurements.append(dict(plane_nm=cfg["spacing_nm"]*(cfg["detectors"][0]["position"][0]
            -sum(cfg["objects"][0][key][0] for key in ["start","size"])),
            peak_nm=a["focal_nm"],peak_y=a["peak_y"],Y_nm=a["Y_nm"],Z_nm=a["Z_nm"],
            ref_Y_nm=b["Y_nm"],ref_Z_nm=b["Z_nm"],center_gain=a["center"]/b["center"],
            flux_ratio=a["flux"]/b["flux"]))
    for k in ("y","z","x"):
        np.savetxt(folder/(name+"_"+k+".csv"),np.stack([d[-1][k] for d in (sample,blank)],axis=-1),
                   delimiter=",",header="sample_Ey2,blank_Ey2",comments="")
    (folder/(name+".json")).write_text(json.dumps(dict(config=cfg,windows=measurements),
                                            ensure_ascii=False,indent=2),encoding="utf8")
    print(name,measurements,flush=True)


if __name__=="__main__":
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True,parents=True)
    for name in ["box","fwg"]:
        run(name,out)
