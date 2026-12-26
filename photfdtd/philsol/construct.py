"""Reconstruct longitudinal and magnetic fields from the transverse solution."""


def extra_feilds(k0, beta, Ex, Ey, matrices):
    """Apply scalar factors to vectors to avoid copying sparse operators."""
    Hz = 1j * (matrices["uy"] @ Ex - matrices["ux"] @ Ey) / k0
    Hx = (-1j * (matrices["vx"] @ Hz) - k0 * (matrices["epsy"] @ Ey)) / beta
    Hy = (k0 * (matrices["epsx"] @ Ex) - 1j * (matrices["vy"] @ Hz)) / beta
    Ez = 1j * (matrices["epszi"] @ (matrices["vx"] @ Hy - matrices["vy"] @ Hx)) / k0
    return Ez, Hx, Hy, Hz

