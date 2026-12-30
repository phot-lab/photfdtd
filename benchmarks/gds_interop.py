"""Independent GDSII fixtures for validating the KLayout bridge with gdstk."""
import argparse
import math
from pathlib import Path
import sys
import tempfile

import gdstk as g
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def generate(dst):
    """Generate nondefault units, hierarchy, a hole and a rib with overlaps."""
    dst.mkdir(parents=True,exist_ok=True)
    lib=g.Library(name='UNITS_TEST',unit=2e-6,precision=2e-9)
    pad=lib.new_cell("PAD")
    pad.add(g.rectangle((-.15,-.1),(.15,.1),layer=1))
    bend=lib.new_cell("MASK")
    bend.add(g.Reference(pad,origin=(.4,0),columns=2,rows=2,spacing=(.45,.4)))
    bend.add(g.FlexPath([(-.2,-.2),(-.2,0),(0,0)],.08,layer=1,simple_path=True))
    bend.add(g.Polygon([(.1,-.3),(.3,-.3),(.2,-.1)],layer=7,datatype=11))
    top=lib.new_cell("HIER")
    top.add(g.Reference(bend,origin=(-.7,.1),rotation=math.pi/2,x_reflection=True))
    top.add(g.Reference(bend,origin=(.2,-.8),rotation=math.pi/2,magnification=1.5))
    top.add(g.Label('annotation',(0,0),layer=10))
    top.add(*g.boolean(g.rectangle((-.1,.8),(.7,1.6)),g.rectangle((.05,1.0),(.55,1.4)),'not',layer=3,precision=.001))
    lib.write_gds(dst/'hierarchy.gds')
    multi=lib.new_cell('OTHER')
    multi.add(g.rectangle((0,0),(.8,.8),layer=12,datatype=42))
    lib.write_gds(dst/'two_tops.gds')
    lib=g.Library(name='DRAWN_SILICON',unit=1e-6,precision=1e-9)
    c=lib.new_cell('RIB')
    c.add(g.rectangle((-1.6,-.25),(1.6,.25),layer=1))
    c.add(g.rectangle((-1.6,-.65),(1.6,.65),layer=2))
    c.add(g.rectangle((-1.65,-.68),(1.65,.68),layer=68))
    lib.write_gds(dst/'rib.gds')
    lib=g.Library(name='CHANNEL',unit=1e-6,precision=1e-9)
    c=lib.new_cell("STRIP")
    c.add(g.rectangle((-1.2,-.2),(1.2,.2),layer=1))
    lib.write_gds(dst/'strip.gds')


def polygons(path, cell, key):
    """Independent read, transforming all references and PATH elements."""
    lib = g.read_gds(path, unit=1e-6)
    top = next(c for c in lib.top_level() if c.name == cell)
    return top.get_polygons(layer=key[0], datatype=key[1])


def xor_area(left, right):
    return sum(p.area() for p in g.boolean(left,right,"xor",precision=.001))


def rule(layer, n, thickness, datatype=0):
    return dict(layer=layer,datatype=datatype,n=n,thickness_nm=thickness,z_nm=0)


def verify_layout(path, target, rules, dx, *, cell=None):
    from photfdtd.gds import inspect_gds, import_gds, export_gds
    from photfdtd.gui import devices, project
    info=inspect_gds(path,cell=cell)
    name=info["cell"]
    original = g.read_gds(path, unit=1e-6)
    expected = set(top.name for top in original.top_level())
    assert set(info["cells"])==expected and name in expected
    assert np.isclose(info["dbu_nm"], original.precision*1e9)
    options=dict(cell=name,dimension=2,spacing_nm=dx,padding_nm=6*dx,
                 background_n=1.,mapping=rules,wavelength_nm=1550)
    converted=import_gds(path,**options)
    c=converted["config"]
    assert not c["sources"] and not c["detectors"]
    assert project.validate(c,_allow_layout=True)["config"]==c
    keep={(r["layer"],r["datatype"]):r for r in rules if not r.get("skip")}
    mapping=[]
    for i,obj in enumerate(c["objects"]):
        meta=obj["gds"]
        key=meta["layer"],meta["datatype"]
        assert key in keep
        mapping.append(dict(index=i,layer=key[0],datatype=key[1]))
        mask=devices.mask_for(obj)
        assert mask is not None and np.any(mask)
    export_gds(c,target,cell="REBUILT",mapping=mapping,precision_nm=1,mode="layout")
    again=g.read_gds(target,unit=1e-6)
    assert np.isclose(again.precision*1e9,1.)
    assert len(again.top_level())==1
    assert {(p.layer,p.datatype) for p in again.top_level()[0].get_polygons()}==set(keep)
    for key in keep:
        a=polygons(path,name,key)
        b=polygons(target,"REBUILT",key)
        area=xor_area(a,b)
        print(path.name,name,key,"DBU nm",info["dbu_nm"],"XOR um2",area,flush=True)
        assert area < 1e-9
    return converted


def check_strip(path):
    from photfdtd.gds import import_gds
    from photfdtd.gui import worker,project
    dx=40
    imp=import_gds(path,cell="STRIP",dimension=2,spacing_nm=dx,padding_nm=320,
                   background_n=1.,mapping=[rule(1,1.7,220)],wavelength_nm=1200)
    cfg=imp["config"]
    assert cfg["shape"]==[76,26,1],cfg["shape"]
    assert np.allclose(imp["report"]["origin_nm"],[-1520,-520,0])
    cfg.update(backend="numpy",steps=450,sources=[
        dict(name="src",type="point",position=[12,13,0],waveform="gaussian",
             polarization="z",amplitude=1.,wavelength_nm=1200)],
        detectors=[dict(name="out",type="point",component="Ez",position=[63,13,0])])
    manual=dict(cfg,objects=[dict(name="control",type="waveguide",start=[8,8,0],
                                   size=[60,10,1],n=1.7)])
    expected=np.ones((76,26))
    expected[8:68,8:18]=1.7**-2
    with tempfile.TemporaryDirectory() as work:
        data=[]
        for i,c in enumerate((cfg,manual)):
            c=project.validate(c)["config"]
            folder=Path(work)/str(i)
            folder.mkdir()
            project.save(folder/"config.json",c)
            grid=worker.setup(c)
            np.testing.assert_allclose(grid.inverse_permittivity[:,:,0,2],expected)
            worker.solve(folder)
            with np.load(folder/"result.npz",allow_pickle=False) as z:
                data.append([z[k] for k in ("E","H","traces")])
        peak=np.max(np.abs(data[0][2]))
        errors=[np.max(np.abs(a-b)) for a,b in zip(*data)]
        print("strip mask 600 cells",cfg["steps"],"steps, probe peak",peak,"errors E/H/probe",errors)
        assert peak>0 and max(errors)<1e-11


def check_stack(dst):
    """A clipped 3D stack with different indices exposes overlap mistakes."""
    from photfdtd.gds import import_gds, export_gds
    from photfdtd.gui import worker, project
    rows=[rule(2,2.3,90),rule(1,3.476,220),dict(layer=68,datatype=0,skip=True)]
    imp=import_gds(dst/"rib.gds",mapping=rows,cell="RIB",dimension=3,spacing_nm=10,
                   background_n=1.444,padding_nm=40,clip_nm=[-400,-650,400,650])
    c=imp["config"]
    assert c["shape"]==[88,138,30]
    assert np.allclose(imp["report"]["origin_nm"],[-440,-690,-40])
    c.update(backend="numpy",steps=8,sources=[
        dict(name="src",type="point",position=[20,69,16],waveform="gaussian",
             polarization="y",amplitude=1.,wavelength_nm=1550)])
    grid=worker.setup(project.validate(c)["config"])
    expected=np.full((88,138,30), 1.444**-2)
    expected[4:84,4:134,4:13]=2.3**-2
    expected[4:84,44:94,4:26]=3.476**-2
    for j in range(3):
        np.testing.assert_allclose(grid.inverse_permittivity[...,j],expected)
    print("3D clipped xyz",c["shape"],"component cells",expected.size*3,"all matched")
    del grid
    maps=[dict(index=0,layer=2,datatype=0),dict(index=1,layer=1,datatype=0)]
    target=dst/"material.gds"
    export_gds(c,target,cell="PLANE",mapping=maps,mode="slice",z_index=8)
    core=g.rectangle((-.4,-.25),(.4,.25))
    base=g.rectangle((-.4,-.65),(.4,.65))
    wings=g.boolean(base,core,"not")
    assert xor_area(polygons(target,"PLANE",(1,0)),[core])<1e-9
    assert xor_area(polygons(target,"PLANE",(2,0)),wings)<1e-9
    print("3D slice at z-index 8, later layer wins, XOR=0")


def check_complement(dst):
    from photfdtd.gds import import_gds, export_gds
    from photfdtd.gui import devices
    imp=import_gds(dst/"strip.gds",mapping=[dict(rule(1,2.,220),polarity="negative")],
                   dimension=2,spacing_nm=20,padding_nm=120,clip_nm=[-1200,-600,1200,600])
    c=imp["config"]
    mask=devices.mask_for(c["objects"][0])
    assert int(mask.sum())==120*40
    outline=g.rectangle((-1.2,-.6),(1.2,.6))
    core=g.rectangle((-1.2,-.2),(1.2,.2))
    for mode,expected in (("layout",[core]),("slice",g.boolean(outline,core,"not"))):
        path=dst/(mode+".gds")
        export_gds(c,path,mapping=[dict(index=0,layer=1,datatype=0)],mode=mode)
        assert xor_area(polygons(path,"TOP",(1,0)),expected)<1e-9
        print("negative mask",mode,"XOR=0")


def run(dst, ebeam):
    from photfdtd.gds import inspect_gds
    generate(dst)
    assert inspect_gds(dst/"two_tops.gds")["cell"] is None
    complex_rules=[rule(1,1.6,220),rule(3,1.7,90),rule(7,1.8,110,11),
                   dict(layer=10,datatype=0,skip=True)]
    verify_layout(dst/"hierarchy.gds",dst/"round.gds",complex_rules,20)
    verify_layout(dst/"two_tops.gds",dst/"other.gds",[rule(12,1.5,90,42)],20,cell="OTHER")
    check_strip(dst/"strip.gds")
    check_complement(dst)
    check_stack(dst)
    if ebeam:
        skip=[dict(layer=1,datatype=10,skip=True),dict(layer=68,datatype=0,skip=True)]
        for folder,device,layer,n,dx in (
            ("EBeam","ebeam_y_adiabatic_500pin",1,3.476,60),
            ("EBeam","taper_si_simm_1550",1,3.476,60),
            ("EBeam_SiN","taper_SiN_750_800",4,2.,20)):
            verify_layout(ebeam/folder/(device+".gds"),dst/(device+".gds"),
                          [rule(layer,n,220 if layer==1 else 400),*skip],dx)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ebeam",type=Path,help="Installed SiEPIC EBeam gds directory")
    cli.add_argument("--fixtures",type=Path,help="Write only the four synthetic GDS fixtures")
    args=cli.parse_args()
    if args.fixtures:
        generate(args.fixtures)
    else:
        with tempfile.TemporaryDirectory() as out:
            run(Path(out),args.ebeam)
