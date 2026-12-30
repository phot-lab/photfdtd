"""Headless checks of plotting coordinates, spectral calibration and downloads."""

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import plots


def example():
    shape = (16, 9, 3)
    n = 128
    cfg = {"name": "synthetic", "steps": n, "shape": list(shape), "spacing_nm": 40,
           "detectors": [{"component": c, "position": [2, 1, 1], "name": "D" + str(i)}
                         for i, c in enumerate(("Ez", "Hx"))]}
    field = np.arange(np.prod(shape) * 3, dtype=float).reshape((*shape, 3))
    x = np.arange(n)
    return dict(config=cfg, E=field, H=-field, dt_s=0.5e-15,
                traces=np.array([2 * np.sin(2 * np.pi * x / 16), np.ones(n)]))


class PlotDataTests(unittest.TestCase):
    def test_refined_component_coordinates_and_profile(self):
        from photfdtd.gui.probe_analysis import recalculate
        data = example()
        cfg = data["config"]
        edges = [[0,40,60,70,80,*range(120,561,40)],
                 [0,40,80,120,140,150,160,170,200,240], [0,30,40,80]]
        cfg["_mesh_edges_nm"] = edges
        data["design_config"] = {"spacing_nm":40}
        payload = plots.export_data(data, "npz")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            self.assertEqual(json.loads(str(archive["design_config"])),data["design_config"])
            self.assertEqual(json.loads(str(archive["config"]))["_mesh_edges_nm"],edges)
        for comp in ("Ex","Ey","Ez","Hx","Hy","Hz","|E|","|H|"):
            # Index (2,4,1) spans [60,70] × [140,150] × [30,40] nm.
            expected = [(.065,.145,.035)[i] if comp.startswith("|") or
                        ((comp[-1] == axis) == (comp[0] == "E")) else (.06,.14,.03)[i]
                        for i,axis in enumerate("xyz")]
            with self.subTest(component=comp):
                for plane in ("xy","yz","xz"):
                    location = dict(x=2,y=4,z=1)
                    omitted, = set("xyz") - set(plane)
                    csv_data = plots.export_data(data,"csv","field",comp,plane,location[omitted])
                    row = list(csv.DictReader(io.StringIO(csv_data.decode())))[
                        location[plane[1]] * cfg["shape"]["xyz".index(plane[0])] + location[plane[0]]]
                    np.testing.assert_allclose([float(row[axis+"_um"]) for axis in "xyz"],expected)
                cut = recalculate(data,dict(kind="profile",axis="x",position=[2,4,1],component=comp))
                self.assertAlmostEqual(cut["x"][2],expected[0])
                np.testing.assert_allclose(cut["position_um"],expected)
        cfg["_mesh_edges_nm"][0][1] = 0
        with self.assertRaises(ValueError):
            plots.export_data(data,"csv","field","Ez")

    def test_refined_map_cell_boundaries_and_probe(self):
        data = example()
        cfg = data["config"]
        edges = [np.cumsum([0]+[10+5*(i%5) for i in range(n)]).tolist() for n in cfg["shape"]]
        cfg["_mesh_edges_nm"] = edges
        chart = plots._chart_data(data,"field","Hx","xy",1,0)
        chart.update(zh=False,ports=True)
        fig = plots._field_figure(chart,True)
        ax=fig.axes[0]
        xy = ax.collections[0].get_coordinates()
        np.testing.assert_allclose(xy[0,:,0],np.array(edges[0])/1000)
        np.testing.assert_allclose(xy[:,0,1],np.array(edges[1])/1000)
        self.assertAlmostEqual(ax.lines[0].get_xdata()[0],.025)
        self.assertAlmostEqual(ax.lines[0].get_ydata()[0],.0175)
        self.assertAlmostEqual(chart["normal_um"],.0175)
        self.assertEqual(ax.get_aspect(),1)
        for ext in ("svg","png","pdf"):
            self.assertTrue(plots.render_plot(data,component="Hx",format=ext,dpi=90,ports=True))

    def test_refined_profile_uses_archive_bounds(self):
        from photfdtd.gui.analysis_store import recipes
        from photfdtd.gui.project import save
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = example()
            design = dict(data["config"],shape=[8,9,3],mesh_regions=[{"axis":"x"}])
            save(root / "config.json",design)
            np.savez(root / "result.npz", config=json.dumps(data["config"]))
            profile = dict(kind="profile",axis="y",component="Ez",position=[15,2,1])
            action = dict(action="create",revision=0,name="Cut",analysis=profile)
            saved = recipes(root,action)
            self.assertEqual(saved["analyses"][0]["analysis"],profile)
            profile["position"][0] = 16
            with self.assertRaises(ValueError):
                recipes(root,dict(action,revision=1))

    def test_probe_spectra_phase_and_exports(self):
        from photfdtd.gui.probe_analysis import recalculate
        data = example()
        # H was sampled half a step later than E. A shifted 64-sample crop
        # must preserve the absolute phase of the known 125 THz carrier.
        phase = np.deg2rad(-37.)
        t = (np.arange(128)+.5)*.5
        data["traces"][1] = 2.5*np.cos(2*np.pi*.125*t + phase) + 1.
        spec = dict(kind="phase", component="Hx",detector=1,t_min_fs=10.25,t_max_fs=41.75)
        result = recalculate(data,spec)
        self.assertEqual(result["samples"],64)
        self.assertAlmostEqual(result["peak_x"],125.)
        self.assertAlmostEqual(result["peak_y"],-37.)
        self.assertIsNone(result["y"][0])
        self.assertIsNone(result["y"][-1])
        json.dumps(result,allow_nan=False)
        raw = plots.export_data(None,"csv","optics",optics=result)
        rows = list(csv.DictReader(io.StringIO(raw.decode())))
        self.assertEqual(rows[0]["phase_deg"],"")
        self.assertAlmostEqual(float(rows[4]["phase_deg"]),-37.)
        spec.update(kind="spectrum",f_min_thz=120.,f_max_thz=130.)
        spectrum = recalculate(data,spec)
        np.testing.assert_allclose(spectrum["x"],[125.])
        self.assertAlmostEqual(spectrum["y"][0],2.5)
        trace = recalculate(data,dict(kind="trace", detector=1,component="Hx"))
        self.assertEqual(trace["x"],t.tolist())
        for value in (result,spectrum,trace):
            saved = json.dumps(value)
            image = plots.render_plot(None,kind="optics",optics=value,format="svg")
            self.assertIn(b"<svg",image)
            self.assertEqual(saved,json.dumps(value))
        with self.assertRaises(ValueError):
            recalculate(data,dict(spec,f_max_thz=110.))
        with self.assertRaises(ValueError):
            recalculate(data,dict(spec,detector=True))
        with self.assertRaises(ValueError):
            recalculate(data,dict(spec,kind="phase",f_min_thz=0.,f_max_thz=0.))

    def test_profile_uses_read_only_mapping(self):
        from photfdtd.gui.probe_analysis import recalculate, estimate_mib
        from unittest.mock import patch
        data = example()
        data["capture"] = dict(kind="ports")
        data["port_eps_0"] = np.array([1.,2.,1.])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"result.npz"
            path.write_bytes(plots.export_data(data))
            with np.load(path,allow_pickle=False) as archive:
                self.assertEqual(json.loads(archive["capture"].item()),data["capture"])
                np.testing.assert_array_equal(archive["port_eps_0"],data["port_eps_0"])
                getter = type(archive).__getitem__
                def forbid_fields(store,key):
                    self.assertNotIn(key,("E","H"))
                    return getter(store,key)
                with patch.object(type(archive),"__getitem__",forbid_fields):
                    for i,axis in enumerate("xyz"):
                        spec = dict(kind="profile",axis=axis,position=[1,1,1],component="|H|")
                        self.assertEqual(estimate_mib(path,spec),32)
                        view = recalculate(path,spec)
                        index = [1,1,1]
                        index[i] = slice(None)
                        np.testing.assert_allclose(view["y"], np.linalg.norm(
                            data["H"][tuple(index)],axis=-1))
                        self.assertAlmostEqual(view["x"][1],.04)
                        self.assertAlmostEqual(view["time_fs"],63.75)
                        self.assertIn(b"<svg",plots.render_plot(
                            path,kind="optics",optics=view,format="svg"))
            with self.assertRaises(ValueError):
                recalculate(path,dict(spec,position=[1,1,3]))

    def test_guided_power_plot_and_export(self):
        # The field-plane overlay switch also uses the name "ports".
        # It must not replace the power arrays when rendering a measurement.
        for waveform, wavelengths in (("continuous", [1550.]), ("gaussian", [1530., 1550., 1570.])):
            count = len(wavelengths)
            data = example()
            optics = dict(kind="ports", waveform=waveform, center_nm=1550.,
                          wavelength_nm=wavelengths, T=[.98]*count, R=[.01]*count,
                          labels=["=1+1","Drop"], directions=[1,-1],
                          ports=[[.48]*count, [.50]*count])
            data["optics"] = json.dumps(optics)
            svg = plots.render_plot(data, kind="optics", format="svg", ports=True)
            self.assertIn(b"Guided port power", svg)
            self.assertIn(b"P2 -x Drop", svg)
            rows = list(csv.reader(io.StringIO(plots.export_data(
                data, kind="optics", format="csv").decode())))
            self.assertEqual(rows[0], ["wavelength_nm","T","R","P1 +x =1+1","P2 -x Drop"])
            self.assertEqual(len(rows), count+1)
            for row, wl in zip(rows[1:], wavelengths):
                self.assertEqual(list(map(float,row)), [wl,.98,.01,.48,.5])
            optics["ports"][0].pop()
            data["optics"] = json.dumps(optics)
            with self.assertRaises(ValueError):
                plots.export_data(data, kind="optics", format="csv")

    def test_time_staggering_and_manifest(self):
        summary = plots.build_result(**example())
        json.dumps(summary, allow_nan=False)
        e, h = summary["detectors"]
        np.testing.assert_allclose(e["time_fs"], np.arange(128) * 0.5)
        np.testing.assert_allclose(h["time_fs"], np.arange(128) * 0.5 + 0.25)
        self.assertAlmostEqual(summary["time_E_fs"], e["time_fs"][-1])
        self.assertAlmostEqual(summary["time_H_fs"], h["time_fs"][-1])
        self.assertAlmostEqual(e["frequency_thz"][8], 125.)
        self.assertAlmostEqual(e["amplitude"][8], 2.)
        self.assertAlmostEqual(h["amplitude"][0], 1.)
        self.assertEqual(max(h["amplitude"][1:]), 0.)

    def test_one_sided_bins_and_nyquist(self):
        for n in (127, 128):
            x = np.arange(n)
            values = 0.75 + 1.25 * np.cos(2 * np.pi * x * 8 / n)
            freq, amp = plots._spectrum(values, 0.5e-15)
            self.assertEqual(len(freq), n // 2 + 1)
            self.assertAlmostEqual(amp[0], 0.75)
            self.assertAlmostEqual(amp[8], 1.25)
            self.assertEqual(np.argmax(amp), 8)
        for n in (2, 4, 128):
            freq, amp = plots._spectrum((-1.) ** np.arange(n), 0.5e-15)
            self.assertAlmostEqual(freq[-1], 1000.)
            self.assertAlmostEqual(amp[-1], 1.)

    def test_mapped_slices_and_csv(self):
        data = example()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.npz"
            data["H"] = np.asfortranarray(data["H"])
            path.write_bytes(plots.export_data(data))
            with np.load(path, allow_pickle=False) as archive:
                for key in ("E", "H"):
                    self.assertIsInstance(plots._field_array(path, archive, key), np.memmap)
            for axis, plane in enumerate(("yz", "xz", "xy")):
                for comp in ("Ex", "Hy", "|E|", "|H|"):
                    result = plots._chart_data(path, "field", comp, plane, 1, 0)
                    ref = np.take(data[comp.strip("|")[0]], 1, axis=axis)
                    expected = (np.linalg.norm(ref, axis=-1) if comp.startswith("|")
                                else ref[..., "xyz".index(comp[-1])])
                    np.testing.assert_allclose(result["values"], expected)
            csv_data = plots.export_data(path, "csv", "field", "Hy", "xz", 2)
            rows = list(csv.DictReader(io.StringIO(csv_data.decode())))
            row = rows[16 + 3]
            self.assertEqual((float(row["x_um"]), float(row["y_um"]), float(row["z_um"])),
                             (0.12, 0.08, 0.04))
            self.assertEqual(float(row["value_sim"]), data["H"][3, 2, 1, 1])
            self.assertAlmostEqual(float(row["time_fs"]), 63.75)
            spectrum = plots.export_data(path, "csv", "spectrum")
            bins = list(csv.DictReader(io.StringIO(spectrum.decode())))
            self.assertEqual(len(bins), 65)
            self.assertAlmostEqual(float(bins[8]["amplitude_sim"]), 2.)
            self.assertAlmostEqual(float(bins[-1]["frequency_THz"]), 1000.)

    def test_current_and_spatial_probes(self):
        data = example()
        line, current = data["config"]["detectors"]
        line.update(type="line", size=[3, 1, 1])
        current.update(type="current", component="I")
        summary = plots.build_result(**data)
        np.testing.assert_allclose(summary["detectors"][1]["time_fs"], np.arange(128) * 0.5 + 0.25)
        data["probe_0"] = np.broadcast_to(data["traces"][0], (3, 1, 1, 128))
        with np.load(io.BytesIO(plots.export_data(data)), allow_pickle=False) as archive:
            np.testing.assert_array_equal(data["probe_0"], archive["probe_0"])
        rows = plots.export_data(data, "csv", "trace", detector=1)
        first = next(csv.DictReader(io.StringIO(rows.decode())))
        self.assertEqual(first["component"], "I")
        self.assertAlmostEqual(float(first["time_fs"]), 0.25)
        svg = plots.render_plot(data, kind="trace", format="svg", lang="en")
        self.assertIn(b"Spatial mean", svg)
        self.assertIn(b"(0.12, 0.04, 0.04)", svg)
        title = "电流时域信号" if plots._chinese_font() else "Current trace"
        svg = plots.render_plot(data, kind="trace", detector=1, format="svg", lang="zh")
        self.assertIn(title.encode(), svg)
        with self.assertRaises(ValueError):
            plots.render_plot(data, lang="fr")

    def test_visible_probe_overlay(self):
        data = example()
        a, b = data["config"]["detectors"]
        a.update(name="Lower", type="line", size=[1, 4, 1])
        b.update(name="Upper", type="block", size=[3, 2, 1], position=[6, 3, 2])
        section = plots.render_plot(data, format="svg", index=1, ports=True)
        self.assertIn(b"Lower", section)
        self.assertNotIn(b"Upper", section)
        self.assertEqual(section.count(b"<image"), 2)
        section = plots.render_plot(data, format="svg", index=2, ports=True)
        self.assertIn(b"Upper", section)
        self.assertNotIn(b"Lower", section)
        section = plots.render_plot(data, format="svg", index=1)
        self.assertNotIn(b"Lower", section)

    def test_invalid_selection(self):
        data = example()
        for options in (dict(kind="trace", detector=-1), dict(kind="spectrum", detector=2),
                        dict(component="flux"), dict(plane="zy"), dict(index=3)):
            with self.assertRaises(ValueError):
                plots.export_data(data, format="csv", **options)

    def test_signed_field_and_vector_graphics(self):
        data = example()
        data["E"] *= 1e-7
        data["E"][0, 0, 1, 2] = -1
        image = plots.render_plot(data, format="png", dpi=96)
        self.assertTrue(image.startswith(b"\x89PNG"))
        svg = plots.render_plot(data, format="svg")
        self.assertIn(b"<svg", svg)
        # The heatmap and color ramp are separate bitmaps; axes and
        # labels remain vector elements at any document magnification.
        self.assertEqual(svg.count(b"<image"), 2)
        self.assertIn(b"<use", svg)
        self.assertIn(b"<path", svg)
        self.assertIn(b"asinh", svg)
        self.assertTrue(plots.render_plot(data, kind="trace", format="pdf").startswith(b"%PDF"))
        self.assertTrue(plots.render_plot(data, kind="spectrum", format="svg").count(b"<path") > 1)


if __name__ == "__main__":
    unittest.main()
