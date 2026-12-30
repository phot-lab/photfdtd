"""Independent guided-mode checks of workbench 3D projects (requires CUDA).

Outputs are relative to the actual +x input mode. A carrier-frequency
eigenprofile is used as a fixed basis across the short pulse scan. Absolute
phase and Yee staggering are retained. These are not fitted peak powers.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import examples, project, worker
from photfdtd.gui._vector_port import vector_mode

C = 299792458.


def run(c, name, cycles=5):
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    c = project.validate(c)["config"]
    grid = worker.setup(c)
    src = c["sources"][0]
    n, p = c["steps"], c["pml"]
    dx = c["spacing_nm"]*1e-9
    dt = grid.time_step
    wavelength = src["wavelength_nm"]*1e-9
    pulse = src["waveform"] == "gaussian"
    ph = 2*np.pi*C*dt/wavelength
    window = round(cycles*2*np.pi/ph)
    length = n if pulse else 2*window
    assert length <= n
    taps = []

    def port(det, sense=1):
        ijk = det["position"]
        rect = tuple(slice(i, i+j) for i,j in zip(ijk, det["size"]))
        normal = det["size"].index(1)
        # (X,Z,-Y) is right-handed on the output of the quarter bend.
        index = [1,2,0] if normal == 0 else [0,2,1]
        lo = list(rect)
        lo[normal] = slice(ijk[normal]-1, ijk[normal])
        eps = 1/worker.host(grid.inverse_permittivity_region(rect)).squeeze(normal)
        eps = eps[...,index].astype(float)
        e,h,b = vector_mode(eps,dx,dt,wavelength,0)
        norm = (e[...,0]*h[...,1].conj()-e[...,1]*h[...,0].conj()).sum().real
        cos = np.sqrt(1.-b*b/4)
        # Store real samples. Reduce each channel on device in batches
        # after stepping to avoid synchronizing the GPU every time step.
        seq = [(grid.E[rect+(axis,)].squeeze(normal), None) for axis in index[:2]]
        seq.extend((grid.H[rect+(axis,)].squeeze(normal),
                    grid.H[tuple(lo)+(axis,)].squeeze(normal)) for axis in index[:2])
        weights = [h[...,1].real,-h[...,0].real,-e[...,1].real/cos,e[...,0].real/cos]
        rec = grid.E.new_empty((4,length,*e.shape[:2]))
        taps.append((seq,rec,weights,norm,cos,sense,np.arcsin(.5*b)*wavelength/(np.pi*dx)))

    xin = src["position"][0]+round(700/c["spacing_nm"])
    port(dict(position=[xin,*src["position"][1:]], size=src["size"]))
    for det in c["detectors"]:
        if det.get("type") in ("block", "line"):
            # Match the source aperture and include all non-PML z cells.
            # Keep different guides on disjoint windows.
            ext = 0 if name == "arc" else 1
            at = det["position"][ext]+det["size"][ext]//2
            r = min(round((1200 if name == 'taper' else 880)/c['spacing_nm']),
                    at-p, c['shape'][ext]-p-at-1)
            if name in ("mmi","directional_coupler","mzi"):
                other = next(x for x in c["detectors"] if x is not det)
                r = min(r,(abs(at-other["position"][ext]-other["size"][ext]//2)-1)//2)
            center = list(det["position"])
            center[ext] = at-r
            center[2] = p
            extent = list(det["size"])
            extent[ext],extent[2] = 2*r+1,c["shape"][2]-2*p
            port(dict(position=center,size=extent), -1 if det["name"]=="Drop" else 1)
    points = [grid.E[tuple(d["position"])+("xyz".index(d["component"][-1]),)]
              for d in c["detectors"] if d.get("type") == "point"]
    signals = grid.E.new_empty((len(points),n))
    for q in range(n):
        grid.step()
        if q >= n-length:
            for seq,record,*_ in taps:
                for i,(field,lhs) in enumerate(seq):
                    record[i,q-(n-length)] = field if lhs is None else .5*(field+lhs)
        for i,field in enumerate(points):
            signals[i,q] = field

    traces = []
    for _, rec, weights, norm, cos, sense, neff in taps:
        # The E and H integrals are normalized separately. Retain their
        # signs until the directional amplitudes have been separated.
        projected = []
        for i, weight in enumerate(weights):
            w = torch.as_tensor(np.ascontiguousarray(weight.ravel()),device=rec.device,dtype=rec.dtype)
            projected.append(worker.host(rec[i].reshape(length,-1) @ w).astype(float))
        traces.append((projected[0]+projected[1],projected[2]+projected[3],norm,cos,sense))
    nm = np.arange(-50.,51.)+src["wavelength_nm"] if pulse else np.array([src["wavelength_nm"]])

    def measure(first, subwindow=window):
        omega = 2*np.pi*C*dt*1e9/nm
        sl = (slice(0,round(n*.8) if first else n) if pulse
              else slice(length-2*subwindow,length-subwindow) if first
              else slice(length-subwindow,length))
        time_axis = np.arange(n-length,n)[sl]
        out = []
        for i in range(0,len(omega),8):
            w = omega[i:i+8]
            angles = np.outer(time_axis,w)
            if pulse:
                coeff = np.exp(-1j*angles)
            else:
                mat = np.column_stack((np.cos(angles), np.sin(angles), np.ones(len(angles))))
                fit = np.linalg.pinv(mat)
                coeff = (fit[0]-1j*fit[1])[:,None]
            columns = []
            for e,h,norm,cos,sense in traces:
                ce = e[sl] @ coeff
                ch = sense*(h[sl] @ coeff)*np.exp(-.5j*w)
                columns.extend([cos*abs(ce+sign*ch)**2/(4*norm) for sign in (1,-1)])
            out.append(np.column_stack(columns))
        v = np.vstack(out)
        assert np.isfinite(v).all() and np.min(v[:,0]) > np.max(v[:,0])*1.e-4
        return v/v[:,:1],v[:,0]

    a,inc = measure(False)
    earlier,_ = measure(True)
    j = len(nm)//2
    row = a[j]
    result = dict(shape=c["shape"],steps=n,backend=c["backend"],dt_fs=dt*1.e15,
                  mode_index=[t[-1] for t in taps],waveform=src["waveform"],
                  wavelength_nm=src["wavelength_nm"],R=row[1],T=sum(row[2::2]),
                  ports=row[2::2].tolist(),backward=row[3::2].tolist(),
                  incident=inc[j],delta=np.max(abs(a[j,1:]-earlier[j,1:])),
                  max_delta=np.max(abs(a[:,1:]-earlier[:,1:])),
                  gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20)
    if not pulse:
        # Independent Poynting check using the measured fields directly,
        # without any eigenprofile, modal impedance or projection weights.
        t = ph*np.arange(n-window,n)
        fit = np.linalg.pinv(np.column_stack((np.cos(t),np.sin(t),np.ones(len(t)))))
        flux = []
        for _,rec,*_ in taps:
            coeff = rec.new_tensor(fit[:2].copy())
            fields = worker.host(coeff @ rec[:,-window:].reshape(4,window,-1))
            u,v,hu,hv = fields[:,0].astype(float)-1j*fields[:,1]
            direct = (u*hv.conj()-v*hu.conj()).sum()*np.exp(.5j*ph)
            flux.append(direct.real/inc[j])
        result["cycles"] = cycles
        result["direct_flux"] = flux
        result["direct_T"] = sum(flux[1:])
        result["net_input_error"] = flux[0]-(1-row[1])
        if cycles > 5:
            short,_ = measure(False,round(5*2*np.pi/ph))
            result["short_T"] = sum(short[j,2::2])
    if name in ("ysplitter","mmi"):
        result["imbalance"] = abs(row[2]-row[4])/result["T"]
        x1,x2 = [t[1] for t in taps[1:]]
        result["Ey_mirror"] = float(torch.linalg.norm(x1[0]-x2[0].flip(1))/torch.linalg.norm(x1[0]))
    if pulse:
        # Integrate the pulse over time without a narrowband DFT. H is
        # interpolated by half a time step and corrected at the carrier.
        power = []
        for e,h,norm,cos,sense in traces:
            hc = sense*(h[1:]+h[:-1])/(2*np.cos(.5*ph))
            power.extend([cos*np.sum((e[1:]+sign*hc)**2)/(4*norm) for sign in (1,-1)])
        result["pulse_port_ratios"] = (np.asarray(power[1:])/power[0]).tolist()
        result["pulse_total"] = sum(power[2::2])/power[0]
        result["spectrum"] = np.column_stack((nm,a[:,1:])).tolist()
        result["peaks_nm"] = nm[a[:,2::2].argmax(axis=0)].tolist()
        result["maxima"] = a[:,2::2].max(axis=0).tolist()
        result["minima"] = a[:,2::2].min(axis=0).tolist()
        result["arrival_fs"] = []
        for signal in worker.host(signals):
            envelope = np.convolve(signal.astype(float)**2,np.ones(round(2*np.pi/ph)),mode="same")
            result["arrival_fs"].append(np.argmax(envelope)*dt*1.e15)
    result["seconds"] = time.monotonic()-start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--dx",type=float)
    parser.add_argument("--factor",type=float,default=1.)
    parser.add_argument("--options",type=json.loads,default={})
    parser.add_argument("--params",default="")
    parser.add_argument("--pulse",action="store_true")
    parser.add_argument("--cycles",type=int,default=5)
    parser.add_argument("--backend",default="torch.cuda.float32")
    a = parser.parse_args()
    if a.params:
        a.options.update({k:float(v) for k,v in (item.split("=") for item in a.params.split(","))})
    a.out.mkdir(parents=True,exist_ok=True)
    for name in a.names:
        try:
            if name in examples.CONTROLS and not a.options and a.dx is None:
                c = examples.control(name, dimension=3)
            elif name in examples.CONTROLS:
                c = examples.example("phc_waveguide",a.dx,dimension=3,defect=name=="phc_w1",**a.options)
            else:
                c = examples.example(name,a.dx,dimension=3,**a.options)
            if name == "ring":
                c["sources"][0]["waveform"] = "gaussian"
                c["sources"][0]["wavelength_nm"] = 1552
            if a.pulse:
                c["sources"][0]["waveform"] = "gaussian"
            c["backend"] = a.backend
            c["steps"] = round(c["steps"]*a.factor)
            result = run(c,name,a.cycles)
            (a.out/(name+".json")).write_text(project.dumps(dict(config=c,result=result)),encoding="utf8")
            result.pop("spectrum",None)
            print(name,project.dumps(result),flush=True)
        except Exception:
            print("ERROR",name,flush=True)
            traceback.print_exc()
            gc.collect()


if __name__=="__main__":
    main()
