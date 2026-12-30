"""Verify GUI-generated conformal media against NumPy, including staggered fields."""

import argparse
import gc
import os
from time import perf_counter

import numpy as np
import psutil

from conformal_check import build, circle, model, polygon, _cells, worker


def prism():
    vertices = [[680, 480], [1840, 1120], [1840, 1600], [680, 960]]
    obj = polygon(40, vertices)
    obj["gds"].update(dimension=3, z_nm=315, thickness_nm=413)
    obj["start"], obj["size"] = _cells(obj["gds"])
    c = model(40, (64, 58, 32), [obj], (10, 26, 12), 5)
    c["sources"][0]["polarization"] = "y"
    return c


def synchronize(cuda):
    if cuda:
        import torch

        torch.cuda.synchronize()


def sample(c, method, backend):
    numba = backend == "numba"
    cuda = ".cuda" in backend
    if cuda:
        import torch

        torch.cuda.init()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    os.environ["PHOTFDTD_CPU"] = "numba" if numba else "0"
    os.environ.setdefault("NUMBA_NUM_THREADS", "3")
    gc.collect()
    process = psutil.Process()
    before = process.memory_info().rss
    tic = perf_counter()
    g = build(dict(c, backend=("numpy" if numba else backend)), method)
    synchronize(cuda)
    setup = perf_counter() - tic
    after = process.memory_info().rss
    warmup = 32
    for _ in range(warmup):
        g.step()
    synchronize(cuda)

    def snapshot():
        return np.stack([worker.host(g.E), worker.host(g.H)])

    snapshots = [snapshot()]
    times = []
    assert (c["steps"] - warmup) % 3 == 0
    for _ in range(3):
        start = perf_counter()
        for q in range((c["steps"] - warmup) // 3):
            g.step()
        synchronize(cuda)
        times.append(3000 * (perf_counter() - start) / (c["steps"] - warmup))
        snapshots.append(snapshot())
    end = process.memory_info().rss
    peak = torch.cuda.max_memory_allocated() / 2**20 if cuda else 0.0
    values = np.stack(snapshots, axis=1)
    assert np.isfinite(values).all() and abs(values).max() > 0
    mask = g.inverse_permittivity_region((slice(None),) * 3)
    return (values, worker.host(mask).copy()), dict(
        setup_ms=round(setup * 1000, 2),
        ms_step=round(np.median(times), 5),
        RSS_MiB=round(end / 2**20, 1),
        setup_delta_MiB=round((after - before) / 2**20, 1),
        torch_peak_MiB=round(peak, 2),
        packed=getattr(g, "_material_ids", None) is not None,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--backends",
        nargs="+",
        default=[
            "numpy",
            "numba",
            "torch.float64",
            "torch.float32",
            "torch.cuda.float64",
            "torch.cuda.float32",
        ],
    )
    p.add_argument("--steps", default=320, type=int)
    args = p.parse_args()
    for geo, c in [("disk", circle(40)), ("prism", prism())]:
        c["sources"][0]["polarization"] = "y"
        c["steps"] = args.steps
        for method in (
            ("stair", "conformal", "tensor") if geo == "disk" else ("stair", "conformal")
        ):
            refs = None
            for backend in args.backends:
                (fields, inv), stats = sample(c, method, backend)
                if refs is None:
                    refs = fields, inv
                if backend == "numpy":
                    print(
                        "E/H max of sampled fields",
                        np.max(abs(fields), axis=(2, 3, 4, 5)),
                        flush=True,
                    )
                e, h = (np.max(abs(x - y)) / np.max(abs(y)) for x, y in zip(fields, refs[0]))
                eps = np.max(abs(inv - refs[1]))
                print(
                    geo, method, backend, stats, "relative_E_H", e, h, "abs_inv", eps, flush=True
                )
                tol = 1.0e-4 if backend.endswith("32") else 1.0e-11
                assert max(e, h, eps) < tol


if __name__ == "__main__":
    main()
