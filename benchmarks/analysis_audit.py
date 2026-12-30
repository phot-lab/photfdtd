"""Build and solve custom workbench analyses without an example identifier."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photfdtd.gui import plots, project, worker


def line(name, x, y, height):
    return dict(name=name, type="line", position=[x,y,0], size=[1,height,1])


def box(name, x, y, w, h, n):
    return dict(type="box", name=name, start=[x,y,0], size=[w,h,1], n=n)


def source(x,y,height,profile,waveform="continuous"):
    return dict(line("Input",x,y,height), amplitude=1., wavelength_nm=1550.,
                polarization="y", profile=profile, waveform=waveform)


def sample(kind, backend="numpy"):
    """All dimensions start in cell coordinates. Optional remeshing follows design."""
    c = dict(name="Independent "+kind, backend=backend, schema_version=2, background_n=1.)
    if kind in ("mirror", "mirror_substrate"):
        # Five quarter-wave pairs on a mismatched, semi-infinite substrate.
        c = sample("ar",backend)
        c.update(name="Independent "+kind,shape=[525,24,1],steps=11800)
        c["detectors"][1]["position"][0] = 440
        c["objects"] = [box("Base",375,0,150,24,1.45)]
        for j in range(5):
            c["objects"].extend([box(f"H{j}",150+45*j,0,20,24,1.9375),
                                 box(f"L{j}",170+45*j,0,25,24,1.55)])
        if kind == "mirror_substrate":
            c["analysis"]["reference_keep"] = [0]
    elif kind in ("ar","glass","off_design","with_substrate"):
        # sqrt(n0*ns) = 1.25, and 1.25 * 310 nm = 1550 nm / 4.
        layers = [box("Glass",172,0,188,24,1.5625)]
        if kind != "glass":
            width = 31 if kind in ("ar","with_substrate") else 62
            layers.append(box("Coating",172-width,0,width,24,1.25))
        c.update(spacing_nm=10, shape=[360,24,1], pml=48, steps=4572,
                 objects=layers, sources=[source(65,0,24,"plane","gaussian")],
                 detectors=[dict(name="Back", position=[95,12,0],component="Ey"),
                            dict(name="Forward",position=[250,12,0],component="Ey")],
                 analysis=dict(kind="rt",reflection=0,transmission=1))
        if kind == "with_substrate":
            c["analysis"].update(reference_keep=[0],min_nm=1300,max_nm=1800,samples=101)
    elif kind in ("lens", "near_plane"):
        # Phase compensation at a flat exit face of a stepped cylindrical lens.
        # For n0=1 and n=2, reduce the center thickness by the extra free-space path.
        strips = []
        for k in range(-11,12):
            thickness = 40 - round(math.hypot(75,7*k)-75)
            strips.append(box(f"Zone {k+12}",90-thickness,97+7*k,thickness,7,2.))
        c.update(spacing_nm=40,shape=[245,201,1],pml=12,steps=2050,
                 objects=strips,sources=[source(20,16,169,"gaussian")],
                 detectors=[dict(line("Plane",165 if kind=="lens" else 145,16,169),component="Ey")],
                 analysis=dict(kind="focus",plane=0,axis_y=100,exit_x=90,focus_nm=3000))
    elif kind in ("straight", "straight_pulse"):
        c.update(spacing_nm=30,shape=[210,151,1],pml=12,steps=3600,background_n=1.444,
                 yee_average=True,objects=[box("Core",0,68,210,15,2.8)],
                 sources=[dict(source(20,27,97,"mode"),direction=1)],
                 detectors=[dict(line(name,x,27,97),component="Ey")
                            for name,x in (("Incident",46),("Output",180))],
                 analysis=dict(kind="ports",input=0,outputs=[1],directions=[1]))
        if kind == "straight_pulse":
            c["steps"]=2100
            c["sources"][0]["waveform"]="gaussian"
            c["analysis"].update(min_nm=1450,max_nm=1650,samples=51)
    elif kind in ("splitter","splitter_pulse"):
        from photfdtd.gui import analysis, examples
        c=examples.example("ysplitter", waveform="gaussian" if kind.endswith("_pulse") else "continuous")
        c.update(backend=backend,name="Split-port projection")
        if kind == "splitter":
            c["steps"]=4300
        c["detectors"].insert(0,analysis.input_probe(c))
        c["analysis"]=analysis.suggest(c,"ports")
    elif kind in ("short", "long", "fwg15", "focus15"):
        from photfdtd.gui import examples, remesh
        c = sample("converted_fwg",backend) if kind == "focus15" else examples.example("fwg")
        c["backend"] = backend
        if kind in ("short", "long"):
            obj = c["objects"][0]
            cells = 40 if kind == "short" else 60
            obj["params"]["focal_cells"] = cells
            c["detectors"][0]["position"][0] = obj["start"][0]+obj["size"][0]+cells
        else:
            c = remesh.remesh(c,15)["config"]
    elif kind in ("converted_tff","converted_grating","converted_fwg"):
        from photfdtd.gui import analysis, examples
        c = examples.example(kind.split("_",1)[1])
        c["backend"] = backend
        del c["optical"]
        c["analysis"] = analysis.suggest(c, "focus" if kind.endswith("fwg") else "rt")
    else:
        raise ValueError(kind)
    return c


def execute(c, output):
    """Validate, serialize, reload, solve, export, then re-read the archive."""
    import numpy as np
    output.mkdir(parents=True, exist_ok=False)
    checked = project.validate(c)["config"]
    project.save(output/"config.json",checked)
    assert project.validate(project.load(output/"config.json"))["config"] == checked
    worker.solve(output)
    result = project.load(output/"result.json")
    archive = output/"result.npz"
    with np.load(archive,allow_pickle=False) as raw:
        assert json.loads(str(raw["config"])) == checked
        assert json.loads(str(raw["optics"])) == result["optics"]
    for fmt in ("svg","png","pdf"):
        (output/f"analysis.{fmt}").write_bytes(plots.render_plot(
            archive, kind="optics",format=fmt,dpi=120,lang="zh"))
    (output/"analysis.csv").write_bytes(plots.export_data(archive,kind="optics",format="csv"))
    return result["optics"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("cases",nargs="+")
    parser.add_argument("--backend",default="numpy")
    args=parser.parse_args()
    for name in args.cases:
        data=execute(sample(name,args.backend),args.output/name)
        if data["kind"] == "rt":
            i=data["wavelength_nm"].index(1550.)
            print(name,data["R"][i],data["T"][i],data["theory_R"][i],data["max_balance_error"])
        elif data["kind"] in ("focus","fwg"):
            print(name,data["peak_nm"],data["width_nm"],data["reference_width_nm"],max(data["intensity"]))
        else:
            i=data["wavelength_nm"].index(1550.)
            print(name,data["T"][i],data["R"][i],[a[i] for a in data["ports"]],data["max_window_delta"])


if __name__=="__main__":
    main()
