"""Analytic power waves, multi-drive inversion and optical transmission format."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photfdtd import interconnect
from photfdtd.gui import examples, smatrix
from photfdtd.gui._modes import slab_mode


class OpticalInterchange(unittest.TestCase):
    def test_power_waves_with_yee_offsets(self):
        dx, wl = 30e-9, 1550e-9
        dt = .99*dx/(np.sqrt(2)*299792458)
        omega = 2*np.pi*299792458*dt/wl
        eps = np.full(91, 1.444**2)
        eps[38:53] = 2.8**2
        profile, _, b = slab_mode(eps, dx, dt, wl, in_plane=True, return_b=True, average=True)
        k = 2*dx/(299792458*dt)*np.sin(.5*omega)
        angle = np.arcsin(.5*b)
        # Construct E and H from simultaneous counterpropagating power waves.
        # The two H samples are evaluated at their own positions and times.
        profile /= np.sqrt(.5*dx*(k/b)*np.cos(angle)*np.dot(eps,profile**2))
        a, r = .7+.25j, -.36+.14j
        q = np.arange(575)[:, None]
        e = np.real((a+r)*profile*np.exp(-1j*omega*q)) + .17
        h = sum(np.real((a*np.exp(1j*z)-r*np.exp(-1j*z))*profile*eps*k/b
                        *np.exp(-1j*omega*(q+.5))) for z in [-angle, angle])*.5
        measured = smatrix._project(np.stack((e,h)), eps, np.array([wl]), dx, dt, True, True)
        np.testing.assert_allclose(measured[:,0], [a,r], atol=1.e-12)

    def test_matrix_inversion_and_delay(self):
        f = np.linspace(192e12,194e12,21)
        s = np.zeros((len(f),2,2),complex)
        s[:,0,1] = s[:,1,0] = .9*np.exp(2j*np.pi*f*72e-15)
        inputs = np.broadcast_to(np.array([[.7j, .04], [.03j, -.8]]), s.shape)
        waves = np.stack((inputs, s@inputs))
        r = smatrix._report(f, np.stack((waves, waves)), 8e-17, 3000)
        np.testing.assert_allclose(r["real"]+1j*np.asarray(r["imag"]), s, atol=1.e-14)
        np.testing.assert_allclose(r["sigma_max"], .9, atol=1.e-14)
        np.testing.assert_allclose([t[1][0] for t in r["group_delay_s"]], 72e-15, atol=1.e-26)
        self.assertIsNone(r["group_delay_s"][0][0][0])
        with self.assertRaises(ValueError):
            smatrix._matrix(np.ones_like(inputs), s)
        with self.assertRaises(ValueError):
            smatrix._matrix(np.zeros_like(inputs), s)

    def test_nonreciprocal_file_and_phase_unwrap(self):
        f = np.linspace(191e12, 193e12, 11)
        s = np.empty((len(f),2,2),complex)
        s[:] = np.array([[.01,.15j],[.8-.3j,0.]])
        s[:,1,0] *= np.exp(1j*np.linspace(0,7,len(f)))
        ports = [dict(name="port 1", side="left"),dict(name="port 2", side="right")]
        text = interconnect.to_dat(dict(frequency_hz=f, real=s.real, imag=s.imag),dict(ports=ports))
        self.assertIn('("port 2","mode 1",1,"port 1",1,"transmission")',text)
        result = interconnect.from_dat(text)
        np.testing.assert_allclose(result["real"]+1j*np.asarray(result["imag"]), s, atol=1.e-14)
        self.assertEqual([p["side"] for p in result["ports"]],["left","right"])
        with self.assertRaises(ValueError):
            interconnect.from_dat(text.replace('"transmission")','"transmission",1e-12)'))
        with self.assertRaises(ValueError):
            interconnect.from_dat(text.rsplit("\n",2)[0])
        with self.assertRaises(ValueError):
            interconnect.to_dat(dict(frequency_hz=f, real=s.real, imag=0),dict(ports=ports))

    def test_headerless_descending(self):
        data = "('port 1',TE,1,'port 1',1,'transmission')\n(2,3)\n2e14 0.1 1\n1e14 0.2 0"
        r = interconnect.from_dat(data)
        self.assertEqual(r["frequency_hz"], [1e14,2e14])
        self.assertAlmostEqual(r["real"][0][0][0], .2)
        self.assertEqual(r["ports"][0],dict(name="port 1",side=None,mode="TE"))

    def test_suggest_and_bounds(self):
        for name, expected in [("waveguide",2),("ysplitter",3),("directional_coupler",4)]:
            c = examples.example(name, dimension=2, capture=True)
            old = deepcopy(c)
            spec = smatrix.suggest(c)
            self.assertEqual(len(spec["ports"]),expected)
            smatrix.validate(c,spec)
            self.assertEqual(c,old)
            for bad in (dict(x=c["pml"]+2), dict(y0=0), dict(name="x\n"),
                        dict(name=spec["ports"][1]["name"])):
                broken = deepcopy(spec)
                broken["ports"][0].update(bad)
                with self.assertRaises(ValueError):
                    smatrix.validate(c,broken)


if __name__ == "__main__":
    unittest.main()
