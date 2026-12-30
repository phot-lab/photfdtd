"""Workbench S-parameter job and archive contract, without an FDTD launch."""
import csv
from contextlib import ExitStack
from http.client import HTTPConnection
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np

from photfdtd.gui import examples, jobs, project, server, smatrix, smatrix_job
from photfdtd.interconnect import from_dat


class MatrixJob(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.app = stack.enter_context(server.create_server(self.root,0))
        for module in (jobs,server):
            stack.enter_context(patch.object(module,"available_mib",lambda: 4096))
        self.worker = stack.enter_context(patch.object(jobs.Jobs,"_run"))
        thread = threading.Thread(target=self.app.serve_forever,args=(.01,))
        thread.start()
        stack.callback(thread.join)
        stack.callback(self.app.shutdown)
        self.c = examples.example("waveguide",dimension=2,capture=True)
        self.spec = self.call("smatrix/suggest",self.c)
        self.request = dict(config=self.c,spec=self.spec)

    def call(self,path,payload=None,expected=200):
        conn = HTTPConnection(*self.app.server_address,timeout=10)
        try:
            body = json.dumps(payload).encode() if payload is not None else None
            conn.request("POST" if body else "GET","/api/"+path,body=body,
                         headers={"Content-Type":"application/json"})
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status,expected,data[:256])
            if response.getheader("Content-Type","").startswith("application/json"):
                return json.loads(data)
            return data
        finally:
            conn.close()

    def test_job_and_interchange(self):
        check = self.call("smatrix/validate",self.request)
        self.assertGreater(check["estimated_mib"],0)
        record = self.call("smatrix/run",self.request,202)
        self.app.jobs.thread.join()
        self.worker.assert_called_once()
        self.assertEqual(record["kind"],"smatrix")
        self.assertEqual(record["steps"],2*self.c["steps"])
        job = "jobs/"+record["id"]
        folder = self.app.jobs.folder(record["id"])
        self.assertEqual(self.call(job+"/ports"),self.spec)
        self.assertEqual(self.call(job+"/config"),check["config"])
        self.call("smatrix/run",self.request,409)
        self.call(job+"/export?format=dat",expected=409)
        data = dict(frequency_hz=[299792458e9/1550],wavelength_nm=[1550],
                    real=[[[.1,.2],[.6,.4]]],imag=[[[0.,-.1],[.8,0.]]],
                    group_delay_s=[[[None]*2]*2],warnings=[])
        with patch.object(smatrix,"run",return_value=data):
            smatrix_job.solve(folder)
        meta = dict(record,status="completed")
        project.save(folder/"job.json",meta)
        self.app.jobs = jobs.Jobs(self.root)
        self.assertEqual(self.call(job+"/result")["spec"],self.spec)
        self.call(job+"/plot",expected=404)
        self.call(job+"/analyze",{},400)
        self.call(job+"/export?format=png",expected=400)
        csv_rows = list(csv.DictReader(io.StringIO(self.call(job+"/export?format=csv").decode())))
        self.assertEqual(len(csv_rows),4)
        self.assertEqual((csv_rows[2]["output"],csv_rows[2]["input"]),("2","1"))
        self.assertEqual(float(csv_rows[2]["power_ratio"]),1.)
        self.assertEqual(csv_rows[2]["group_delay_s"],"")
        optical = from_dat(self.call(job+"/export?format=dat").decode())
        matrix = np.array(optical["real"])+1j*np.array(optical["imag"])
        with np.load(io.BytesIO(self.call(job+"/download")),allow_pickle=False) as archive:
            np.testing.assert_allclose(archive["S"],matrix,atol=1e-14)
            self.assertEqual(archive["S"][0,1,0],.6+.8j)
            self.assertTrue(np.isnan(archive["group_delay_s"]).all())

    def test_one_use_approval_and_cancel(self):
        estimate = jobs.RESUME_MIB+20
        with patch.object(jobs,"available_mib",lambda: estimate), patch.object(
                smatrix,"validate",return_value=dict(self.request,estimated_mib=estimate,output_mib=8)):
            first = self.call("smatrix/run",self.request,409)
            token = first["confirmation"]["token"]
            retry = dict(config=self.request,memory_confirmation=token)
            launch = self.call("smatrix/run",retry,202)
            self.app.jobs.thread.join()
            self.assertTrue(launch["memory_confirmed"])
            self.call("jobs/"+launch["id"]+"/cancel",{},202)
            self.assertTrue(self.app.jobs.cancelled.is_set())
            self.app.jobs.current = None
            self.assertEqual(self.call("smatrix/run",retry,409)["code"],"memory_confirmation_invalid")
        self.call("smatrix/validate",dict(self.request,spec={}),400)


if __name__=="__main__":
    unittest.main()
