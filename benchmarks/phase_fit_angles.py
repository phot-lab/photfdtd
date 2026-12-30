"""Measure uniform-medium numerical frequency from periodic FDTD standing waves."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd import fdtd
from photfdtd.gui import worker,project


def wave(mx,my,fit):
    n,dx,m=1.8,40.,100
    wl=n*dx*m/np.hypot(mx,my)
    c=dict(name="Periodic optical wave",shape=[m+1,m+1,1],backend="numpy",pml=0,spacing_nm=dx,
           background_n=n,phase_fit=fit,schema_version=2,steps=80,detectors=[],objects=[],
           sources=[dict(type="point",name="Seed",position=[3,3,0],polarization="z",amplitude=1.,
                         wavelength_nm=float(wl),waveform="continuous")])
    grid=worker.setup(project.validate(c)["config"])
    grid.sources.clear()
    grid[0,:,:]=fdtd.PeriodicBoundary()
    grid[:,0,:]=fdtd.PeriodicBoundary()
    xx,yy=np.ogrid[:m+1,:m+1]
    field=np.cos((2*np.pi/m)*(mx*xx+my*yy))
    grid.E[:,:,0,2]=field
    trace=[]
    for _ in range(c["steps"]):
        grid.step()
        trace.append(np.vdot(field[:-1,:-1],grid.E[:-1,:-1,0,2]).real)
    trace=np.array(trace)
    u=trace[2:-1]
    omega=np.arccos(np.dot(trace[1:-2]+trace[3:],u)/(2*np.dot(u,u)))/grid.time_step
    error=omega/(2*np.pi*299792458e9/wl)-1
    return dict(angle_deg=float(np.degrees(np.arctan2(my,mx))),carrier_nm=float(wl),phase_fit=fit,
                frequency_relative_error=float(error))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plate",action="store_true",help="Also compare the 173 nm film to the Airy solution")
    args=parser.parse_args()
    for direction in [(5,0),(4,3),(4,4)]:
        for fit in [False,True]:
            print(json.dumps(wave(*direction,fit)),flush=True)
    if args.plate:
        import conformal_check as reference
        from unittest.mock import patch
        original=reference.build
        for enabled in (False,True):
            # Match the empty reference and the sample to the same update rule.
            def build(config,method):
                return original(dict(config,phase_fit=enabled),method)
            with patch.object(reference,"build",build):
                print("phase_fit",enabled,flush=True)
                reference.plate(40,["conformal"])
