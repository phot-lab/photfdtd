"""Compare GUI mirror reduction with the same PEC/PML full-domain stencil.

The input files stay at the original dimensions. Compare plane flux from
independent raw E and H probes after spatial and temporal collocation.
"""
import argparse
from copy import deepcopy
import gc
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import devices, examples, materials, project, worker


def model(name):
    """The y-normal electric sample lives on j+1/2, the z field on j."""
    if name=="strip":
        c = deepcopy(project.DEFAULT)
        c.update(symmetry={"y":-1, "z":1},yee_average=True)
        ports = c["detectors"]
        # Retain D1. Integrate an auxiliary common window around the core.
        ports.append(dict(name="out",type="block",position=[102,29,16],
                          size=[1,14,8],component="Ey"))
    elif name == "ysplitter":
        c = examples.example(name, capture=False)
        c["symmetry"] = {"y": -1}
        c.pop("capture", None)
        ports = c["detectors"]
    else:
        three = name.startswith("3")
        pol = "z" if name.endswith("Ez") else "y"
        ny, nz = (25, 20) if three else (34 if pol == "z" else 35, 1)
        p, nx = 3, 44
        symmetry = {"y": -1 if pol == "y" else 1}
        if three and name != "3d_half":
            symmetry["z"] = 1
        src = dict(type="point", name="source", polarization=pol, amplitude=1.,
                   position=[9, ny//2, nz//2], wavelength_nm=1200, waveform="gaussian")
        objects = []
        if three:
            objects = [dict(name="core", type="waveguide", n=2.5, start=[0,9,8], size=[nx,7,4])]
        if name == "3d_mode":
            src.update(type="plane", profile="mode", position=[9,4,4], size=[1,17,12])
        ports = [
            dict(name="O", type="block" if three else "line", component="E"+pol,
                 position=[31,p,p if three else 0], size=[1,ny-2*p,nz-2*p if three else 1]),
            dict(name="FarPoint", type="point", component="E"+pol,
                 position=[31,ny-p-2,nz-p-2 if three else 0])]
        c = dict(name=name, shape=[nx,ny,nz], schema_version=2, spacing_nm=75,
                 steps=180 if three else 132, pml=p, background_n=1.,
                 backend="numpy", symmetry=symmetry, yee_average=True, objects=objects,
                 sources=[src], detectors=ports)
    # Include x-1 and x so the magnetic field can be averaged onto the
    # second plane. Retain the original single-plane monitors as well.
    for d in list(ports):
        if d.get("type") in ("line", "block"):
            x, y, z = d["position"]
            ports.append(dict(type="block",name="flux"+d["name"],position=[x-1,y,z],
                              size=[2,*d["size"][1:]],component=d["component"]))
    return c


def flux(e, h, c, dt):
    dx = c["spacing_nm"]*1.e-9
    area = dx if c["shape"][2] == 1 else dx*dx
    e = e[:,1]
    h = (h[:,0]+h[:,1])*.5
    src = c["sources"][0]
    def cross(a, b):
        return a[...,1]*b[...,2]-a[...,2]*b[...,1]
    if src["waveform"] == "gaussian":
        aligned = .5*(e[:-1]+e[1:])
        return float(np.sum(cross(aligned,h[:-1]))*area*dt)
    omega = 2*np.pi*299792458.e9*dt/src["wavelength_nm"]
    q = omega*np.arange(len(e))[-round(5*2*np.pi/omega):]
    fit = np.linalg.pinv(np.stack([np.cos(q),np.sin(q),np.ones_like(q)],axis=1))
    def phasor(field):
        return np.tensordot(fit[0]-1j*fit[1],field[-len(q):],axes=1)
    return float(np.real(np.sum(cross(phasor(e),phasor(h).conj())*np.exp(.5j*omega)))*area*.5)


def simulate(c, full):
    from photfdtd.gui import symmetry
    grid = worker.setup(c,full_reference=full)
    # Independently assemble the intended full layout, average neighbouring
    # cell values at Yee edges, then compare the part retained by the solver.
    layout = np.full(c["shape"],c["background_n"]**2,dtype=np.float64)
    for obj in c["objects"]:
        sl = tuple(slice(i,i+n) for i,n in zip(obj["start"],obj["size"]))
        mask = devices.mask_for(obj)
        if mask is None:
            layout[sl] = obj["n"]**2
        else:
            for level,key in ((1,"n"),(2,"n2")):
                if key in obj:
                    layout[sl][mask==level] = obj[key]**2
    region = tuple(slice(0,min(n,m)) for n,m in zip(c["shape"],grid.shape))
    actual = 1./worker.host(grid.inverse_permittivity_region(region))
    for component in range(3):
        eps = layout.copy()
        for axis,n in enumerate(c["shape"]):
            if axis != component and n > 1:
                side = eps.swapaxes(axis,0)
                side[1:] = .5*(side[:-1]+side[1:])
        np.testing.assert_allclose(actual[...,component],eps[region],rtol=2.e-6)
    steps = c["steps"]
    probes = [worker._Probe(grid, d, steps) for d in c["detectors"]]
    for q in range(steps):
        materials.apply_loss(grid)
        grid.step()
        for probe in probes:
            probe.sample(q)
    fields = [symmetry.full_field(grid, key).copy() for key in ("E", "H")]
    samples = [[worker.host(channel).copy() for channel in probe.samples] for probe in probes]
    dt = grid.time_step
    powers = [flux(*v,c,dt) for v,d in zip(samples,c["detectors"]) if d["name"].startswith("flux")]
    return fields, samples, np.array(powers), list(grid.E.shape[:3]), grid.E.nbytes+grid.H.nbytes


def error(measured, reference):
    return float(np.max(np.abs(measured-reference))/max(1.e-200,np.max(np.abs(reference))))


def parity(fields, signs):
    """Yee j+1/2 samples pair with N-1-j; integer nodes with N-j."""
    residual = 0.
    for key, sign in signs.items():
        axis = "xyz".index(key)
        for electric, field in zip((True,False),fields):
            plane = field.swapaxes(0,axis)
            for component in range(3):
                shifted = (component == axis) == electric
                part = plane[int(not shifted):,...,component]
                delta = part - (-sign if shifted else sign)*part[::-1]
                residual = max(residual,np.max(abs(delta))/np.max(abs(plane)))
    return float(residual)


def audit(name, backend, archive):
    gc.collect()
    config = model(name)
    config["backend"] = backend
    info = project.validate(config)
    c = info["config"]
    a, u, p, full, ref_bytes = simulate(c,True)
    gc.collect()
    b, v, r, reduced, live_bytes = simulate(c,False)
    field_err = [error(bi,ai) for ai,bi in zip(a,b)]
    probe_err = max(error(vi,ui) for pair in zip(u,v) for ui,vi in zip(*pair))
    net_err = error(r,p)
    assert all(tuple(t.shape)==(*c["shape"],3) for t in a+b)
    metrics = dict(name=name, backend=backend, physical=c["shape"], full=full, reduced=reduced,
                   full_EH_bytes=ref_bytes, reduced_EH_bytes=live_bytes, steps=c["steps"],
                   field_error=field_err, probe_error=probe_err, flux_error=net_err,
                   parity_error=parity(a,c["symmetry"]),
                   full_flux=p.tolist(), reduced_flux=r.tolist())
    if len(p)==2:
        metrics["imbalance"] = float(abs(r[0]-r[1])/np.sum(np.abs(r)))
    if archive:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            project.save(root/"config.json",c)
            worker.solve(root)
            with np.load(root/"result.npz",allow_pickle=False) as z:
                assert json.loads(str(z["config"]))==c
                metrics["archive_error"]=max(error(z[k],bi) for k,bi in zip(("E","H"),b))
                obs = [worker.host(z["probe_"+str(i)]) for i,d in enumerate(c["detectors"])
                       if d.get("type") in ("line","block")]
                predicted = [np.moveaxis(vi[0][...,"xyz".index(d["component"][1])],0,-1)
                             for vi,d in zip(v,c["detectors"]) if d.get("type") in ("line","block")]
                metrics["archive_probe_error"]=max(error(i,j) for i,j in zip(obs,predicted))
    print(json.dumps(metrics,allow_nan=False),flush=True)
    assert np.all(p>0)
    threshold = 1.e-4 if backend.endswith("32") else 1.e-8
    assert max(*field_err,probe_err,net_err,metrics["parity_error"],metrics.get("archive_error",0.),
               metrics.get("archive_probe_error",0.)) < threshold


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases",nargs="+",
                        choices=["2d_Ey","2d_Ez","3d_half","3d_quarter","3d_mode","ysplitter","strip"])
    parser.add_argument("--backend",default="numpy")
    parser.add_argument("--archive",action="store_true")
    args=parser.parse_args()
    for case in args.cases:
        audit(case,args.backend,args.archive)
