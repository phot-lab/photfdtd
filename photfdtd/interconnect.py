"""Single-mode optical N-port interchange. Frequencies in Hz, exp(-i ω t).

S[f, output, input] contains complex power-wave ratios. Lumerical text
stores their linear magnitude and unwrapped phase in radians. We keep the
entire phase in each sample, with no separate group-delay header.
"""
import re

import numpy as np

_LABEL = re.compile(r"""[^"'(),\[\]\\\r\n]{1,80}""")
_SIDE = re.compile(r"""\[\s*["']([^"']+)["']\s*,\s*["'](LEFT|RIGHT|TOP|BOTTOM)["']\s*\]""", re.I)
_BLOCK = re.compile(
    r"""\(\s*["']([^"']+)["']\s*,\s*["']?([^"',]+?)["']?\s*,\s*1\s*,"""
    r"""\s*["']([^"']+)["']\s*,\s*1\s*,\s*["']transmission["']\s*\)""", re.I)


def label(value):
    if (not isinstance(value, str) or not value.isprintable() or value != value.strip()
            or not _LABEL.fullmatch(value)):
        raise ValueError("请使用简单的非空端口名 / Invalid optical port or mode label")
    return value


def to_dat(result, spec):
    """Return complete Lumerical transmission blocks without clipping or symmetrizing."""
    ports = spec["ports"]
    names = [label(p["name"]) for p in ports]
    f = np.asarray(result["frequency_hz"], dtype=float)
    real = np.asarray(result["real"], dtype=float)
    imag = np.asarray(result["imag"], dtype=float)
    if (not names or len({n.casefold() for n in names}) != len(names) or f.ndim != 1 or not f.size
            or real.shape != (len(f), len(names), len(names)) or imag.shape != real.shape
            or not np.isfinite(real).all() or not np.isfinite(imag).all()
            or not np.isfinite(f).all() or np.min(f) <= 0 or not np.all(np.diff(f) > 0)):
        raise ValueError("Invalid frequencies, ports or S matrix")
    s = real+1j*imag
    lines = []
    if any(p.get("side") for p in ports):
        for name, port in zip(names, ports):
            side = str(port.get("side")).upper()
            if side not in ("LEFT", "RIGHT", "TOP", "BOTTOM"):
                raise ValueError("All optical port positions must be supplied together")
            lines.append(f'["{name}","{side}"]')
    for i, out in enumerate(names):
        mode = label(ports[i].get("mode", "mode 1"))
        for j, incoming in enumerate(names):
            lines.extend((f'("{out}","{mode}",1,"{incoming}",1,"transmission")',
                          f'({len(f)}, 3)'))
            z = s[:, i, j]
            lines.extend(f"{x:.16e} {m:.16e} {a:.16e}"
                         for x, m, a in zip(f, np.abs(z), np.unwrap(np.angle(z))))
    return "\n".join(lines) + "\n"


def from_dat(text):
    """Parse a complete one-mode transmission file with a common frequency axis.

    Reject multimode, swept-parameter, residual-phase and incomplete tables.
    Accept optional port positions, bare TE labels and either frequency order.
    """
    rows = iter(x.strip() for x in text.lstrip("\ufeff").splitlines()
                if x.strip() and not x.lstrip().startswith("#"))
    positions, modes, names, blocks = {}, {}, {}, {}
    freq = None
    for row in rows:
        side = _SIDE.fullmatch(row)
        if side and not blocks:
            name = label(side[1])
            if name in positions:
                raise ValueError("Duplicate port position")
            positions[name] = side[2].lower()
            continue
        h = _BLOCK.fullmatch(row)
        if not h:
            raise ValueError("Expected a single-mode transmission block without group-delay header")
        out, mode, inc = map(label, h.groups())
        if modes.setdefault(out, mode) != mode or (out, inc) in blocks:
            raise ValueError("Inconsistent mode or duplicate block")
        names.update({out: None, inc: None})
        shape = re.fullmatch(r"\(\s*([1-9]\d*)\s*,\s*3\s*\)", next(rows, ""))
        if not shape:
            raise ValueError("Expected a positive row count and three columns")
        data = []
        for _ in range(int(shape[1])):
            fields = next(rows, "").split()
            if len(fields) != 3:
                raise ValueError("Missing or invalid transmission samples")
            data.append(tuple(map(float, fields)))
        f, m, a = np.asarray(data).T
        if not np.isfinite(data).all() or np.min(m) < 0 or np.min(f) <= 0:
            raise ValueError("Nonfinite sample, negative magnitude or nonpositive frequency")
        if f[0] > f[-1]:
            f, m, a = f[::-1], m[::-1], a[::-1]
        if not np.all(np.diff(f) > 0) or (freq is not None and not np.array_equal(f, freq)):
            raise ValueError("Non-monotone or inconsistent frequency axes")
        freq = f
        blocks[out, inc] = m*np.exp(1j*a)
    if not blocks or len(blocks) != len(names)**2 or (positions and positions.keys() != names.keys()):
        raise ValueError("Missing port definitions or incomplete S matrix")
    order = list(positions or names)
    ports = [dict(name=n, side=positions.get(n), mode=modes[n]) for n in order]
    s = np.array([[blocks[i, j] for j in order] for i in order]).transpose(2, 0, 1)
    return dict(ports=ports, frequency_hz=freq.tolist(), wavelength_nm=(299792458e9/freq).tolist(),
                real=s.real.tolist(), imag=s.imag.tolist())
