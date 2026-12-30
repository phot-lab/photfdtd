"""Independent single-mode SiEPIC DAT read/write and four-port network comparison."""
from pathlib import Path
import argparse
import sys
import csv
import math
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photfdtd.interconnect import from_dat, to_dat


def truth(data):
    # Independent parser for the two SiEPIC fixtures only.
    lines = iter(x.strip() for x in data.splitlines() if x.strip())
    paths = {}
    for line in lines:
        if line.startswith("["):
            continue
        assert line.startswith("(")
        items = next(csv.reader([line[1:-1].replace("'", '"')]))
        assert len(items) == 6 and items[-1] == "transmission" and items[2] == items[4] == "1"
        pair = tuple(int(items[i].split()[-1]) - 1 for i in (0, 3))
        n, cols = map(int, next(lines)[1:-1].split(","))
        assert cols == 3
        rows = sorted(tuple(map(float, next(lines).split())) for _ in range(n))
        paths[pair] = np.array([complex(math.cos(a), math.sin(a)) * m for f, m, a in rows])
        if len(paths) == 1:
            freq = np.array([f for f, m, a in rows])
        else:
            assert np.array_equal(freq, [f for f, m, a in rows])
    assert len(paths) == 16
    return freq, np.stack([paths[i, j] for i in range(4) for j in range(4)], axis=1).reshape(
        len(freq), 4, 4
    )


def check(path, dst):
    text = path.read_text(encoding="utf-8-sig")
    freq, ref = truth(text)
    r = from_dat(text)
    out = to_dat(r, r)
    if dst:
        dst.mkdir(exist_ok=True, parents=True)
        fn = dst / ("rebuilt_" + path.name)
        fn.write_text(out, encoding="ascii")
        out = fn.read_text(encoding="ascii")
    ff, z = truth(out)
    assert np.array_equal(ff, freq)
    np.testing.assert_allclose(z, ref, atol=4e-13, rtol=2e-13)
    active = abs(ref) > 1e-10
    print(
        path.name,
        ref.shape,
        "max complex error",
        abs(z - ref).max(),
        "magnitude",
        abs(abs(z) - abs(ref)).max(),
        "rad",
        abs(np.angle(z[active] * ref[active].conj())).max(),
    )
    i = int(np.argmin(abs(299792458e9 / freq - 1550)))
    print(
        "center sample",
        i,
        299792458e9 / freq[i],
        "nm",
        list(zip(abs(z[i, :, 0]), np.mod(np.angle(z[i, :, 0]), 2 * np.pi))),
        "power",
        sum(abs(z[i, :, 0]) ** 2),
    )
    print(
        "sigmaMax",
        np.linalg.svd(z, compute_uv=False).max(),
        "reciprocity",
        abs(z - z.transpose(0, 2, 1)).max(),
    )
    # Ports 3 and 4 interconnected by a reciprocal lossy feedback line.
    # Compare eliminating internal waves vs. directly solving all four waves.
    span = np.exp(2j * np.pi * freq * 2.1 * 40e-6 / 299792458) * 0.75
    link = span[:, None, None] * np.array([[0, 1], [1, 0]])
    ext = ref[:, :2, :2] + ref[:, :2, 2:] @ link @ np.linalg.solve(
        np.eye(2) - ref[:, 2:, 2:] @ link, ref[:, 2:, :2]
    )
    feed = np.zeros_like(z)
    feed[:, 2:, 2:] = link
    response = np.linalg.solve(np.eye(4) - z @ feed, z[:, :, :2])[:, :2, :]
    print(
        "network max complex error",
        abs(response - ext).max(),
        "power21 min/max",
        abs(response[:, 1, 0]).min() ** 2,
        abs(response[:, 1, 0]).max() ** 2,
    )
    np.testing.assert_allclose(ext, response, rtol=3e-12, atol=3e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    for file in a.fixture:
        check(file, a.out)
