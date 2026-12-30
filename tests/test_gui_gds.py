"""Small in-memory mask fixtures. No desktop KLayout or FDTD job required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import klayout.db as db
except ImportError:
    db = None

from photfdtd.gds import export_gds, import_gds, inspect_gds, layout_source
from photfdtd.gui import devices, mode_solver, project, remesh, examples


def stream(layout):
    options = db.SaveLayoutOptions()
    options.format = "GDS2"
    return layout.write_bytes(options)


def mask(data, layer, datatype=0):
    layout = db.Layout()
    layout.read_bytes(data)
    index = layout.layer(layer, datatype)
    # The recursive iterator borrows its Layout, even when merged() can
    # return a lazy view. Copy the flat output polygons before it expires.
    region = db.Region()
    for shape in layout.top_cell().shapes(index).each():
        region.insert(shape.polygon)
    return region.merged()


@unittest.skipUnless(db is not None, "Install photfdtd[gds]")
class GDS(unittest.TestCase):
    def setUp(self):
        layout = db.Layout()
        layout.dbu = .002
        child = layout.create_cell("CHILD")
        child.shapes(layout.layer(1,7)).insert(db.Box(-200,-100,200,100))
        root = layout.create_cell("ROOT")
        root.insert(db.CellInstArray(child.cell_index(),db.Trans(1,False,100,0)))
        root.shapes(layout.layer(2,0)).insert(db.Box(-50,-200,250,200))
        self.data = stream(layout)
        self.rows = [dict(layer=1,datatype=7,n=3.4,z_nm=0,thickness_nm=220),
                     dict(layer=2,datatype=0,n=1.45,z_nm=-100,thickness_nm=100)]
        self.out = [dict(index=i,layer=row["layer"],datatype=row["datatype"])
                    for i,row in enumerate(self.rows)]

    def test_long_axis_roundtrip(self):
        for w,h in ((60000,640),(640,60000)):
            with self.subTest(extent_nm=(w,h)):
                layout = db.Layout()
                layout.dbu = .001
                cell = layout.create_cell("LONG")
                cell.shapes(layout.layer(1,0)).insert(db.Box(0,0,w,h))
                raw = stream(layout)
                cfg = import_gds(raw, mapping=[dict(layer=1,datatype=0,n=1.8)],
                                 dimension=2,spacing_nm=20,padding_nm=120)["config"]
                self.assertEqual(max(cfg["shape"]),3012)
                project.validate(cfg,_allow_layout=True)
                rebuilt = export_gds(cfg,mapping=[dict(index=0,layer=1,datatype=0)])
                self.assertTrue((mask(raw,1)^mask(rebuilt,1)).is_empty())

    def test_stack_and_history(self):
        info = inspect_gds(self.data)
        self.assertEqual(info["cells"],["ROOT"])
        self.assertEqual(info["layers"][0]["bbox_nm"],[0,-400,400,400])
        imp = import_gds(self.data, mapping=self.rows, padding_nm=120)
        self.assertEqual(imp["report"]["origin_nm"],[-220,-520,-220])
        c = json.loads(json.dumps(imp["config"]))
        self.assertEqual(c["shape"],[42,52,28])
        self.assertEqual(c["sources"],[])
        self.assertEqual(project.validate(c,_allow_layout=True)["config"],c)
        with self.assertRaisesRegex(ValueError,"source"):
            project.validate(c)
        section = mode_solver.preview(dict(config=c,params=dict(axis="y",position=26,
            start=[0,0],size=[42,28],wavelength_nm=1550,count=1,polarization="x",boundary="pec")))
        image = np.array(section["index"])
        np.testing.assert_array_equal(image[6:11,6:36],1.45)
        np.testing.assert_array_equal(image[11:22,11:31],3.4)
        self.assertEqual(np.count_nonzero(image!=1),370)
        finer = remesh.remesh(c,10)["config"]
        self.assertEqual(finer["objects"][0]["size"],[40,80,22])
        self.assertEqual(remesh.remesh(finer,20)["config"]["objects"],c["objects"])
        coarse = c["objects"][0]
        self.assertEqual(len(devices.preview(coarse)["runs"]),20*40)
        self.assertEqual(len(devices.preview(coarse)["outlines"]),1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test.gds"
            export_gds(c,path,mapping=self.out)
            with self.assertRaises(FileExistsError):
                export_gds(c,path,mapping=self.out)
            self.assertEqual(inspect_gds(path)["layers"][0]["bbox_nm"],[0,-400,400,400])

    def test_original_mask_vs_slice(self):
        self.rows[0]["polarity"] = "negative"
        self.rows[1]["skip"] = True
        c = import_gds(self.data,mapping=self.rows,dimension=2,
                       clip_nm=[-200,-600,600,600],padding_nm=0)["config"]
        obj = c["objects"][0]
        self.assertEqual(len(obj["gds"]["polygons"][0]),2)
        self.assertEqual(devices.mask_for(obj).sum(),40*60-20*40)
        original = mask(export_gds(c,mapping=self.out[:1]),1,7)
        self.assertEqual(original.area(),400*800)
        physical = mask(export_gds(c,mapping=self.out[:1],mode="slice"),1,7)
        self.assertEqual(physical.area(),800*1200-400*800)
        self.assertEqual((physical & original).area(),0)
        self.assertEqual((physical | original).area(),800*1200)

    def test_priority_and_material(self):
        self.rows[0]["material"] = "Si"
        imp = import_gds(self.data,mapping=self.rows,dimension=2)
        c = imp["config"]
        self.assertNotEqual(c["objects"][0]["n"],3.4)
        self.assertTrue(any("overlaps" in w["en"] for w in imp["report"]["warnings"]))
        physical = export_gds(c,mapping=self.out,mode="slice")
        self.assertEqual(mask(physical,1,7).area(),0)
        self.assertEqual(mask(physical,2).area(),600*800)
        self.assertEqual(mask(export_gds(c,mapping=self.out),1,7).area(),400*800)

    def test_bad_inputs(self):
        for rows in (self.rows[:1],self.rows*2,
                     [dict(self.rows[0],polarity="unknown"),self.rows[1]],
                     [dict(self.rows[0],thickness_nm=1),self.rows[1]],
                     [dict(self.rows[0],datatype=0),self.rows[1]]):
            with self.assertRaises(ValueError):
                import_gds(self.data,mapping=rows)
        with self.assertRaises(ValueError):
            inspect_gds(b"not a stream")
        with self.assertRaises(ValueError):
            inspect_gds(self.data,"CHILD")
        c = import_gds(self.data,mapping=self.rows)["config"]
        with self.assertRaises(ValueError):
            export_gds(c,mapping=self.out[:1])
        with self.assertRaises(ValueError):
            export_gds(c,mapping=self.out,cell="../TOP")
        c["objects"][0]["start"][0]+=1
        with self.assertRaisesRegex(ValueError,"GDS"):
            project.validate(c,_allow_layout=True)


@unittest.skipUnless(db is not None, "Install photfdtd[gds]")
class NativeDesign(unittest.TestCase):
    @staticmethod
    def diagonal(region):
        return sum(e.dx()!=0 and e.dy()!=0 for poly in region.each() for e in poly.each_edge())

    def test_mmi_design_and_mesh(self):
        for dimension in (2,3):
            with self.subTest(dimension=dimension):
                c = examples.example("mmi", dimension=dimension, capture=True)
                body = c["objects"][0]
                rows = [dict(index=i,layer=1,datatype=0) for i in range(len(c["objects"]))]
                self.assertEqual(layout_source(body),"design")
                design = mask(export_gds(c,mapping=rows),1)
                pixels = mask(export_gds(c,mapping=rows,mode="slice",z_index=body["start"][2]),1)
                self.assertEqual(design.count(),1)
                self.assertGreater(self.diagonal(design),30)
                self.assertEqual(self.diagonal(pixels),0)
                self.assertGreater((design ^ pixels).area(),0)
                # Integral of a cosine taper is its mean width times length.
                p = body["params"]
                length,width = body["size"][:2]
                t = p["transition_cells"]
                area = (length-2*t)*width
                area += (p["inputs"]+p["outputs"])*t*(p["port_cells"]+p["flare_cells"])/2
                area += sum(o["size"][0]*o["size"][1] for o in c["objects"][1:])
                self.assertAlmostEqual(design.area()/(area*c["spacing_nm"]**2),1.,delta=5e-4)
                self.assertEqual(design.bbox().width(),c["shape"][0]*c["spacing_nm"])

    def test_native_variants_and_transpose(self):
        for kind in ("sbend","taper","ysplitter","mmi","directional_coupler","mzi","arc","ring"):
            with self.subTest(kind=kind):
                c = examples.example(kind,dimension=2)
                body = c["objects"][0]
                c["objects"]=[body]
                rows=[dict(index=0,layer=5,datatype=4)]
                design = mask(export_gds(c,mapping=rows),5,4)
                self.assertGreater(self.diagonal(design),0)
                if kind=="ring":
                    self.assertEqual(sum(poly.holes() for poly in design.each()),1)
                    self.assertEqual(design.count(),3)
                body["axis"]="y"
                for v in (body["start"],body["size"],c["shape"]):
                    v[0],v[1]=v[1],v[0]
                flipped = mask(export_gds(c,mapping=rows),5,4)
                self.assertEqual((design.transformed(db.Trans(1,True,0,0))^flipped).area(),0)

    def test_template_and_grid_fallback(self):
        c = dict(shape=[256,128,1],spacing_nm=30,objects=[])
        rows = [dict(index=0,layer=2,datatype=0)]
        for kind in ("mmi","taper","sbend","ysplitter","mzi","directional_coupler"):
            with self.subTest(kind=kind):
                obj = dict(type=kind,name=kind,start=[0,0,0],size=c["shape"],axis="x",n=2.)
                c["objects"]=[obj]
                self.assertEqual(layout_source(obj),"design")
                self.assertGreater(self.diagonal(mask(export_gds(c,mapping=rows),2)),0)
        obj["type"]="arc"
        self.assertEqual(layout_source(obj),"grid")
        old = mask(export_gds(c,mapping=rows),2)
        exact = mask(export_gds(c,mapping=rows,mode="slice"),2)
        self.assertEqual((old^exact).area(),0)

    def test_phc_record_lengths_and_holes(self):
        # Older GDS readers interpret the XY record length as signed.
        for key,holes in (("phc_w1",140),("phc_w0",157)):
            c = examples.control(key,dimension=2)
            rows = [dict(index=i,layer=1,datatype=0) for i in range(len(c["objects"]))]
            data = export_gds(c,mapping=rows)
            offset = 0
            while offset<len(data):
                size = int.from_bytes(data[offset:offset+2],"big")
                self.assertTrue(4<=size<=32767)
                offset += size
            self.assertEqual(offset,len(data))
            self.assertEqual(sum(poly.holes() for poly in mask(data,1).each()),holes)


if __name__=="__main__":
    unittest.main()
