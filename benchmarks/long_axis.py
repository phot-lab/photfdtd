"""Transmit a guided pulse through >1024 cells on uniform and locally graded grids."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import project, worker


def run(backend, refined):
    nx,ny=1152,48
    c=dict(name="Long guided pulse",shape=[nx,ny,1],pml=7,spacing_nm=40.,steps=5200,
           background_n=1.444,backend=backend,schema_version=2,objects=[
               dict(type="waveguide",name="Core",start=[0,19,0],size=[nx,10,1],n=2.35)],
           sources=[dict(name="Input",type="line",profile="mode",polarization="y",direction=1,
                         position=[18,7,0],size=[1,ny-14,1],wavelength_nm=1550.,amplitude=1.,
                         waveform="gaussian")],detectors=[])
    if refined:
        c.update(mesh_regions=[dict(axis="x",start_nm=450*40.,end_nm=680*40.,spacing_nm=32.,growth=1.3)])
    c=project.validate(c)["config"]
    grid=worker.setup(c)
    indices=[30,1070,1086]
    x=np.arange(nx)*40. if not refined else grid.cell_edges[0][:-1]*1e9
    xs=[int(np.argmin(abs(x-i*40))) for i in indices]
    count=c["steps"]
    on_gpu=hasattr(grid.E,"is_cuda") and grid.E.is_cuda
    assert on_gpu == ("cuda" in backend)
    samples=grid.E.new_empty((count,3)) if on_gpu else np.empty((count,3))
    for i in range(count):
        grid.step()
        samples[i]=grid.E[xs,24,0,1]
    signal=worker.host(samples)
    freq=299792458/(1550e-9)
    t=np.arange(count)*grid.time_step
    spectrum=np.exp(2j*np.pi*freq*t)@signal
    path=spectrum[1:]/spectrum[0]
    arrival=np.argmax(abs(signal),axis=0)*grid.time_step
    assert np.all(np.isfinite(path)) and np.all(abs(path)>.65) and np.all(abs(path)<1.3)
    assert arrival[-1]>arrival[0]
    return dict(backend=backend,on_gpu=on_gpu,shape=list(grid.shape),steps=count,
                plane_indices=xs,plane_nm=x[xs].tolist(),dt_s=grid.time_step,
                time_of_flight_fs=((arrival[1:]-arrival[0])*1e15).tolist(),
                field_ratio_squared=(abs(path)**2).tolist(),
                transmission_real=path.real.tolist(),transmission_imag=path.imag.tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("backend",choices=["numpy","torch.cuda.float64"])
    p.add_argument("output",type=Path)
    args=p.parse_args()
    results={}
    for name in ("uniform","refined"):
        results[name]=run(args.backend,name=="refined")
        print(json.dumps(results[name]),flush=True)
    args.output.write_text(json.dumps(results,indent=2),encoding="utf-8")
