"""Check optical single-mode transmission data in a licensed INTERCONNECT installation.

Runs locally using hide=True and no external connections apart from normal
product licensing. SPAR is loaded from the source file. The ONA injects the
first listed port, sampling the other paths in a single frequency-domain run.
"""
import argparse
from pathlib import Path
import sys

import numpy as np


def compare(session, source, output, drive=0):
    from interconnect import from_dat

    data = from_dat(source.read_text(encoding="utf-8-sig"))
    ports = [p["name"] for p in data["ports"]]
    if not 0 <= drive < len(ports):
        raise ValueError("Drive port index out of range")
    observed = [i for i in range(len(ports)) if i != drive]
    frequencies = np.asarray(data["frequency_hz"])
    s = np.asarray(data["real"]) + 1j * np.asarray(data["imag"])
    session.eval("switchtodesign;new;deleteall;")
    session.eval('addelement("Optical N Port S-Parameter");set("load from file",true);')
    session.putv("datfile", source.resolve().as_posix())
    session.eval('set("s parameters filename",datfile);')
    print("loaded", source.name, "port count", len(ports), "passivity", session.get("passivity"))
    if len(frequencies) == 1:
        print("single frequency, no ONA sweep")
        return
    df = (frequencies[-1] - frequencies[0]) / (len(frequencies) - 1)
    if not np.allclose(np.diff(frequencies), df, rtol=1e-10):
        raise ValueError("A uniform frequency grid is required for an exact ONA comparison")
    session.eval('addelement("Optical Network Analyzer");')
    session.set("number of input ports", len(ports) - 1)
    session.set("input parameter", "start and stop")
    session.set("start frequency", float(frequencies[0]))
    # In 2026 R1 the ONA samples a half-open interval [start,stop).
    session.set("stop frequency", float(frequencies[-1] + df))
    session.set("number of points", len(frequencies))
    session.connect("ONA_1", "output", "SPAR_1", ports[drive])
    for j, dest in enumerate(observed, 1):
        session.connect("SPAR_1", ports[dest], "ONA_1", "input " + str(j))
    session.save((output / (source.stem + (f"_drive{drive+1}" if drive else "") + ".icp")).resolve().as_posix())
    session.run()
    for j, dest in enumerate(observed, 1):
        result = session.getresult("ONA_1", f"input {j}/mode 1/transmission")
        f = result["frequency"].ravel()
        measured = next(v for k, v in result.items() if k.endswith(" transmission")).ravel()
        expected = s[:, dest, drive]
        np.savez(
            output / f"{source.stem}_{dest+1}{drive+1}.npz",
            frequency_hz=f,
            measured=measured,
            expected=expected,
        )
        strong = abs(expected) > 1e-8
        phase = np.angle(measured[strong] * np.conjugate(expected[strong]))
        print(
            f"S{dest+1}{drive+1}",
            "frequency_Hz",
            np.max(abs(f - frequencies)),
            "complex",
            np.max(abs(measured - expected)),
            "magnitude",
            np.max(abs(abs(measured) - abs(expected))),
            "phase_rad",
            np.max(abs(phase)) if phase.size else None,
        )
        # ONA adds the frequency increment iteratively. Allow half an ULP
        # per addition plus one ULP for the start and stop conversion.
        atol_hz = (len(frequencies) / 2 + 1) * np.spacing(frequencies.max())
        np.testing.assert_allclose(f, frequencies, rtol=0, atol=atol_hz)
        np.testing.assert_allclose(measured, expected, rtol=0, atol=1e-8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", required=True, type=Path, help="Lumerical api/python directory")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--all-inputs", action="store_true", help="Repeat the ONA measurement for each input")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    if len({f.stem.lower() for f in args.files}) < len(args.files):
        raise ValueError("Choose distinct input file names")
    args.output.mkdir(parents=True, exist_ok=False)
    # The bundled Lumerical Python only needs the pure NumPy DAT adapter.
    sys.path[:0] = [str(args.api), str(Path(__file__).resolve().parents[1] / "photfdtd")]
    import lumapi

    failed = []
    with lumapi.INTERCONNECT(hide=True) as session:
        for file in args.files:
            try:
                compare(session, file, args.output)
                if args.all_inputs:
                    from interconnect import from_dat
                    count = len(from_dat(file.read_text(encoding="utf-8-sig"))["ports"])
                    for drive in range(1, count):
                        compare(session, file, args.output, drive)
            except Exception as exc:
                print(file.name, str(exc))
                failed.append(file.name)
    if failed:
        raise RuntimeError(f"Comparison failed for {failed}")


if __name__ == "__main__":
    main()
