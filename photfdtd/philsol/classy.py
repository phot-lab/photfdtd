import photfdtd.philsol as ps
import numpy as np


class phil_class:
    def __init__(self, n, k0, x_max=None, y_max=None, dx=None, dy=None):
        self.k0 = k0
        self.n = n
        self.num_x, self.num_y, _ = np.shape(n)
        self.Eigs = 1
        self.E_trial = None
        self.P = None
        self.mats = None

        if (dx is None) != (dy is None):
            raise ValueError("Supply both transverse cell spacings")
        if dx is None:
            if x_max is None or y_max is None or min(self.num_x,self.num_y) < 2:
                raise ValueError("Supply dx,dy or both transverse spans")
            dx = x_max / (self.num_x-1)
            dy = y_max / (self.num_y-1)
        self.dx, self.dy = dx, dy
        self.x = np.arange(self.num_x)*dx
        self.y = np.arange(self.num_y)*dy

    def build_stuff(self, x_bound=None, y_bound=None, kx_bloch=0, ky_bloch=0, matrices=None):
        if kx_bloch or ky_bloch:
            raise ValueError("This solver supports only zero-phase periodic boundaries")
        self.P, self.mats = ps.core.eigen_build(
            self.k0,self.n,self.dx,self.dy,
            x_boundary_low=x_bound,x_boundary_high=x_bound,
            y_boundary_low=y_bound,y_boundary_high=y_bound)

    def solve_stuff(self, neigs, beta_trial, extra_fields=None):
        if self.P is None:
            raise ValueError("Call build_stuff before solving")
        self.Eigs = neigs
        self.beta, self.Ex, self.Ey = ps.solve.solve(self.P,
                                                     beta_trial,
                                                     E_trial=self.E_trial,
                                                     neigs=self.Eigs
                                                     )

        if extra_fields == True:

            self.E = np.empty((self.Eigs, self.num_x * self.num_y, 3), dtype=complex)
            self.H = np.empty_like(self.E, dtype=complex)

            for i in range(self.Eigs):
                self.E[i, :, 0] = self.Ex[i, :]
                self.E[i, :, 1] = self.Ey[i, :]
                ez, hx, hy, hz = ps.construct.extra_feilds(self.k0, self.beta[i], self.Ex[i, :], self.Ey[i, :],
                                                           self.mats)
                self.E[i, :, 2] = ez
                self.H[i, :, 0] = hx
                self.H[i, :, 1] = hy
                self.H[i, :, 2] = hz

    def destroy_crap(self, fields=False):

        self.n = None
        self.P = None
        self.mats = None
        self.Ex = None
        self.Ey = None

        if fields == True:
            self.E = None
            self.H = None
