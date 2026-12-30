"""One-use memory admission, using synthetic budgets without allocating grids."""
from contextlib import ExitStack
from copy import deepcopy
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from photfdtd.gui import jobs, pcf, pcf_runner, project, server


class MemoryAdmissionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        self.service = stack.enter_context(server.create_server(self.root, 0))
        self.queue = self.service.jobs
        self.free = jobs.RESUME_MIB + 10
        self.model = dict(deepcopy(project.DEFAULT), shape=[256, 120, 70])
        self.estimate = project.validate(self.model)["estimated_mib"]
        for module in (jobs, server, pcf_runner):
            stack.enter_context(patch.object(module, "available_mib", lambda: self.free))
        self.spawn = stack.enter_context(patch.object(jobs.subprocess, "Popen",
                                                     side_effect=AssertionError("Unexpected worker")))
        thread = threading.Thread(target=self.service.serve_forever, args=(.01,))
        thread.start()
        stack.callback(thread.join)
        stack.callback(self.service.shutdown)

    def post(self, endpoint, request):
        conn = HTTPConnection(*self.service.server_address, timeout=5)
        try:
            conn.request("POST", "/api/"+endpoint, body=json.dumps(request).encode(),
                         headers={"Content-Type":"application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def challenge(self, endpoint="run", request=None):
        if request is None:
            request = self.model
        code, data = self.post(endpoint, request)
        self.assertEqual(code, 409, data)
        self.assertEqual(data["code"], "memory_confirmation")
        details = data["confirmation"]
        self.assertEqual(details["available_mib"], self.free)
        self.assertEqual(details["recommended_mib"], details["estimated_mib"]+jobs.RESERVE_MIB)
        self.assertEqual(details["minimum_mib"], jobs.RESUME_MIB)
        self.assertEqual(details["pause_mib"], jobs.PAUSE_MIB)
        self.assertEqual(details["expires_in_s"], jobs.CONFIRM_SECONDS)
        self.assertEqual(self.queue.list(), [])
        self.assertFalse(list(self.root.iterdir()))
        self.spawn.assert_not_called()
        return dict(config=request, memory_confirmation=details["token"])

    def invalid(self, endpoint, request):
        code, data = self.post(endpoint, request)
        self.assertEqual(code, 409, data)
        self.assertEqual(data["code"], "memory_confirmation_invalid")
        self.assertNotIn("confirmation", data)
        self.assertEqual(self.queue.list(), [])
        self.spawn.assert_not_called()

    def test_expiration_replacement_and_changed_request(self):
        stale = self.challenge()
        with patch.object(jobs.time, "monotonic", return_value=jobs.time.monotonic()+120):
            with self.assertRaises(jobs.MemoryConfirmation) as exc:
                self.queue.start(**stale)
        self.assertIsNone(exc.exception.details)
        previous = self.challenge()
        latest = self.challenge()
        self.invalid("run", previous)
        self.queue.check_memory("fdtd", latest["config"], self.estimate, self.free,
                                latest["memory_confirmation"])
        self.invalid("run", latest)
        request = self.challenge()
        self.invalid("run", dict(request, config=dict(self.model, steps=240)))
        # Even if free RAM recovers, a stale approval cannot start a second run.
        self.free = 65536
        self.invalid("run", request)

    def test_changed_root_and_no_force_flags(self):
        request = self.challenge()
        self.queue.root = self.root / "next"
        self.queue.root.mkdir()
        self.invalid("run", request)
        self.invalid("run", dict(request, memory_confirmation=True))
        self.invalid("run", dict(request, force=True))
        self.assertEqual(self.post("run", dict(self.model, force=True))[0], 400)

    def test_hard_floor_disk_and_busy(self):
        request = self.challenge()
        self.free = jobs.RESUME_MIB-1
        for model in (request, self.model):
            code, data = self.post("run", model)
            self.assertEqual(code, 409)
            self.assertNotIn("confirmation", data)
        self.free = jobs.RESUME_MIB
        request = self.challenge()
        with self.queue.render_lock:
            self.assertEqual(self.post("run", request)[0], 409)
        with patch.object(jobs.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            code, data = self.post("run", request)
            self.assertEqual(code, 409)
            self.assertIn("disk", data["error_en"])
        self.invalid("run", request)
        self.spawn.assert_not_called()

    def test_normal_budget_needs_no_approval(self):
        self.free = self.estimate + jobs.RESERVE_MIB
        self.assertIsNone(self.queue.check_memory("fdtd", self.model, self.estimate, self.free))
        self.free -= 1
        self.challenge()

    def test_modes_and_pcf_use_separate_approvals(self):
        params = dict(axis="x", position=16, start=[0,0], size=[120,70],
                      wavelength_nm=1550, count=6, polarization="any", boundary="periodic")
        modes = dict(config=self.model, params=params)
        for endpoint, request in (("modes", modes), ("pcf", pcf.DEFAULT)):
            with self.subTest(endpoint=endpoint):
                fdtd_token = self.challenge()["memory_confirmation"]
                self.invalid(endpoint, dict(config=request, memory_confirmation=fdtd_token))
                body = self.challenge(endpoint, request)
                # The real mode guard checks again after writing its temporary
                # input. Falling RAM still stops the process before Popen.
                with patch.object(pcf_runner, "available_mib",
                                  side_effect=[self.free, jobs.RESUME_MIB-1]) as free:
                    code, data = self.post(endpoint, body)
                    self.assertEqual(code, 409, data)
                    self.assertEqual(free.call_count, 2)
                    self.assertNotIn("confirmation", data)
                self.invalid(endpoint, body)


if __name__ == "__main__":
    unittest.main()
