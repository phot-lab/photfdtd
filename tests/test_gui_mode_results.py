"""Mode history, independent from FDTD jobs, with global section coordinates."""
import csv
from http.client import HTTPConnection
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from photfdtd.gui import mode_results as modes
from photfdtd.gui.jobs import Busy, Jobs
from photfdtd.gui.server import create_server


def sample():
    config = dict(name="test",shape=[32,20,15],spacing_nm=50,background_n=1.,
                  objects=[],sources=[],detectors=[])
    params = dict(axis="x", position=11, start=[2,4], size=[4,3],
                  wavelength_nm=1550.,count=1,polarization="y",boundary="pec")
    components={field: ("imag" if field.endswith("x") else "real") for field in modes._FIELDS}
    values=np.arange(-6,6).reshape(3,4)/10.
    fields={key:values.tolist() for key in components}
    fields.update(magnitude=(np.sqrt(3)*abs(values)).tolist(),residual=1e-10,neff=1.5)
    result=dict(config=config,params=params,axes=["y","z"],shape=[4,3],dimension=2,
                extent_um=[.10,.30,.20,.35],spacing_nm=50,components=components,
                index=(values+2).tolist(),modes=[fields],propagation="+x")
    return dict(config=config,params=params),result


class ModeHistory(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def test_conformal_section_export_labels(self):
        for conformal, column in ((False, "n"), (True, "sqrt_1_over_Bxx")):
            payload, result = sample()
            if conformal:
                result["config"]["conformal"] = True
                result["index_component"] = "Ex"
            key = modes.store(self.root, payload, result)["id"]
            text = modes.export_data(self.root, key, component="index").decode()
            values = [float(row[column]) for row in csv.DictReader(io.StringIO(text))]
            np.testing.assert_array_equal(values, np.ravel(result["index"]))
            if conformal:
                svg = modes.render_plot(self.root, key, component="index", lang="en")
                self.assertIn(b"Conformal section", svg)
                self.assertIn(b"B_{xx}", svg)
                with np.load(io.BytesIO(modes.export_data(self.root,key,format="npz")),
                             allow_pickle=False) as archive:
                    np.testing.assert_array_equal(archive["index"],result["index"])
                    self.assertEqual(json.loads(archive["metadata"].item())["index_component"], "Ex")

    def test_global_offsets_and_complex_export(self):
        payload,result=sample()
        saved=modes.store(self.root,payload,result)
        key=saved["id"]
        self.assertEqual(modes.load_input(self.root,key),payload)
        self.assertEqual(modes.load_result(self.root,key),saved)
        self.assertEqual(modes.history(self.root)[0]["neff"],[1.5])
        self.assertEqual(Jobs(self.root).list(),[])
        with self.assertRaises(KeyError):
            modes.load_result(self.root,"../..")
        with patch("photfdtd.gui.mode_results.available_mib",return_value=501):
            with self.assertRaises(Busy):
                modes.load_result(self.root,key)
            with self.assertRaises(Busy):
                modes.store(self.root,payload,result)
        for number in (-1,1,True):
            with self.assertRaises(ValueError):
                modes.export_data(self.root,key,mode=number)
        with np.load(io.BytesIO(modes.export_data(self.root,key,format="npz")),
                     allow_pickle=False) as archive:
            ref=np.asarray(result["modes"][0]["Ex"])
            np.testing.assert_array_equal(archive["Ex"][0],1j*ref)
            np.testing.assert_array_equal(archive["Ey"][0],ref)
            np.testing.assert_allclose(archive["y_um"],[.125,.175,.225,.275])
            np.testing.assert_allclose(archive["z_um"],[.225,.275,.325])
            self.assertEqual(json.loads(archive["metadata"].item())["params"],payload["params"])
        text=modes.export_data(self.root,key,component="Ex",part="auto").decode()
        rows=list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(len(rows),12)
        self.assertAlmostEqual(float(rows[4]["y_um"]),.125)
        self.assertAlmostEqual(float(rows[4]["z_um"]),.275)
        self.assertAlmostEqual(float(rows[4]["Ex_imag"]),-.2)
        text=modes.export_data(self.root,key,component="Ex",part="phase").decode()
        rows=list(csv.DictReader(io.StringIO(text)))
        self.assertEqual(rows[6]["Ex_phase_deg"],"")
        self.assertAlmostEqual(float(rows[0]["Ex_phase_deg"]),-90.)
        self.assertAlmostEqual(float(rows[-1]["Ex_phase_deg"]),90.)

    def test_mode_routes_and_restart(self):
        payload,result=sample()
        def request(route, body=None):
            conn=HTTPConnection(*server.server_address,timeout=15)
            try:
                conn.request("POST" if body is not None else "GET","/api/"+route,
                             body=json.dumps(body) if body is not None else None,
                             headers={"Content-Type":"application/json"})
                r=conn.getresponse()
                raw=r.read()
                return r.status,json.loads(raw) if "json" in r.getheader("Content-Type","") else raw
            finally:
                conn.close()

        for session in (0,1):
            with create_server(self.root,0) as server:
                t=threading.Thread(target=server.serve_forever,kwargs={"poll_interval":.05})
                t.start()
                try:
                    with patch("photfdtd.gui.mode_runner.run",return_value=result) as runner:
                        if session==0:
                            self.assertEqual(request("modes")[1]["jobs"],[])
                            with patch("photfdtd.gui.server.available_mib",return_value=550):
                                self.assertEqual(request("modes",payload)[0],409)
                            self.assertEqual(request("modes",{})[0],400)
                            with server.jobs.render_lock:
                                self.assertEqual(request("modes",payload)[0],409)
                            runner.assert_not_called()
                            status,solved=request("modes",payload)
                            self.assertEqual(status,200)
                            runner.assert_called_once()
                            suffix="modes/"+solved["id"]+"/"
                        else:
                            runner.assert_not_called()
                        self.assertEqual(request(suffix+"config")[1],payload)
                        self.assertEqual(request(suffix+"result")[1],solved)
                        self.assertEqual(len(request("modes")[1]["jobs"]),1)
                        self.assertEqual(request("jobs")[1]["jobs"],[])
                        self.assertIn(b"<svg",request(suffix+"plot?format=svg&component=Ex")[1])
                        self.assertTrue(request(suffix+"plot?format=pdf&component=index")[1].startswith(b"%PDF"))
                        self.assertTrue(request(suffix+"plot?format=png")[1].startswith(b"\x89PNG"))
                        self.assertIn(b"y_um",request(suffix+"export?format=csv")[1])
                        self.assertTrue(request(suffix+"export?format=npz")[1].startswith(b"PK"))
                        for q in ("?component=unknown","?dpi=601","?mode=-1","?mode=1"):
                            self.assertEqual(request(suffix+"plot"+q)[0],400)
                        if session:
                            runner.assert_not_called()
                finally:
                    server.shutdown()
                    t.join()


if __name__=="__main__":
    unittest.main()
