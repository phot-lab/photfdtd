"""Carrier-fit Yee runs against TM0 slab dispersion, with equal-domain cost accounting."""
import argparse
import gc
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import project,worker


def tm0(core,width,wl):
    clad=1.444
    k=2*math.pi/wl
    v=k*width/2*math.sqrt(core**2-clad**2)
    lo,hi=0.,min(v,math.pi/2)
    for _ in range(60):
        u=(lo+hi)/2
        if u*math.tan(u)>(core/clad)**2*math.sqrt(v*v-u*u):
            hi=u
        else:
            lo=u
    return math.sqrt(core**2-(2*u/(width*k))**2)


def measure(dx,fit,width,core,backend,carrier,short=False):
    length = 12800 if short else 46080
    nx,ny=length//dx,1920//dx
    pml=280//dx
    c=dict(name="Phase-fit pulse",shape=[nx,ny,1],pml=pml,spacing_nm=dx,steps=(2200 if short else 5200)*40//dx,
           background_n=1.444,backend=backend,schema_version=2,phase_fit=fit,objects=[
               dict(type="waveguide",name="Core",start=[0,(ny-width//dx)//2,0],size=[nx,width//dx,1],n=core)],
           sources=[dict(name="Input",type="line",profile="mode",polarization="y",direction=1,
                         position=[720//dx,pml,0],size=[1,ny-2*pml,1],wavelength_nm=carrier,amplitude=1.,
                         waveform="gaussian")],detectors=[])
    info=project.validate(c)
    tic=perf_counter()
    grid=worker.setup(info["config"])
    start,stop=(7600,11280) if short else (34000,41040)
    lo,hi,step=start//dx,stop//dx,80//dx
    x=np.arange(lo,hi,step)*dx
    count=c["steps"]
    gpu=hasattr(grid.E,"is_cuda") and grid.E.is_cuda
    assert gpu==("cuda" in backend)
    if gpu:
        import torch
        torch.cuda.synchronize()
    setup=perf_counter()-tic
    samples=grid.E.new_empty((count,len(x))) if gpu else np.empty((count,len(x)))
    tic=perf_counter()
    for i in range(count):
        grid.step()
        samples[i]=grid.E[lo:hi:step,ny//2,0,1]
    signal=worker.host(samples)
    elapsed=perf_counter()-tic
    result=[]
    t=np.arange(count)*grid.time_step
    for wl in [carrier*.97,carrier,carrier*1.03]:
        freq=299792458e9/wl
        spectrum=np.exp(2j*np.pi*freq*t)@signal
        phase=np.unwrap(np.angle(spectrum))
        slope,intercept=np.polyfit(x,phase,1)
        measured=slope/(2*np.pi/wl)
        exact=tm0(core,width,wl)
        result.append(dict(wavelength_nm=wl,neff=measured,analytic=exact,error=abs(measured-exact),
                           phase_residual_max_rad=float(np.max(abs(phase-(slope*x+intercept)))),
                           min_field=float(np.min(abs(spectrum)))))
    assert np.isfinite(signal).all()
    return dict(name=c["name"],dx_nm=dx,core=core,width_nm=width,carrier_nm=carrier,fit=fit,backend=backend,
                shape=c["shape"],steps=count,updates=count*nx*ny,setup_s=setup,run_s=elapsed,
                available_estimate_mib=info["estimated_mib"],fit_info=info.get("phase_fit"),measurements=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("cases",nargs="+",choices=["base","fit","fine","second","second_fit","gpu","cost_base","cost_fit","cost_fine"])
    a=p.parse_args()
    a.folder.mkdir(parents=True,exist_ok=True)
    for case in a.cases:
        second=case in ("second","second_fit")
        row=measure(20 if case in ("fine","cost_fine") else 40,case in ("fit","second_fit","gpu","cost_fit"),
                    480 if second else 400,2.15 if second else 2.35,
                    "torch.cuda.float64" if case=="gpu" else "numpy",1450 if second else 1550,short=case.startswith("cost_"))
        (a.folder/(case+".json")).write_text(json.dumps(row,indent=2),encoding="utf-8")
        print(case,row["run_s"],*[m["error"] for m in row["measurements"]],flush=True)
        gc.collect()
