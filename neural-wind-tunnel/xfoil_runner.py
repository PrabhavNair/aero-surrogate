"""Scripted wrapper around the XFoil command-line tool.

XFoil is an old, interactive, text-menu-driven program - normally you type
commands at it one at a time and read results off the screen. To automate
it, we write out the exact sequence of commands we'd type interactively
into a text file, then pipe that whole file in as XFoil's input (its
"keyboard") and capture whatever it prints back out (its "screen").

Quirk specific to this sandbox: XFoil tries to pop up a plot window at
the end of a session, and in this headless environment that always
crashes it (no display to draw on, and this particular build isn't
graceful about failing). We don't actually want plots though - so instead
of fighting that, we just accept the crash: it always happens *after*
XFoil has already printed the number we care about, so we scrape that
number out of the captured text before the crash, and ignore the crash
itself entirely.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# Matches one full iteration block XFoil prints while converging on an
# angle of attack, e.g.:
#    56   rms: 0.2659E-04   max: 0.2284E-03   D at   85  2
#         a = 25.000      CL =  1.1051
#        Cm = -0.1410     CD =  0.30936   =>   CDf =  0.00370    CDp =  0.30566
# We need the rms value too, not just the final a/CL/Cm/CD numbers: XFoil
# keeps printing a block every iteration whether or not it's actually
# converging, so the very last block in the output isn't automatically
# trustworthy - it might just be the last attempt before it gave up.
# Only trust it if rms has actually dropped near zero.
RESULT_PATTERN = re.compile(
    r"rms:\s*([\d.E+-]+).*\n"
    r".*a\s*=\s*([-\d.]+)\s+CL\s*=\s*([-\d.]+)\s*\n"
    r"\s*Cm\s*=\s*([-\d.]+)\s+CD\s*=\s*([-\d.]+)"
)

# XFoil's own Newton iteration targets an rms residual far tighter than
# this, but in practice a run that hasn't gotten below ~1e-3 by the time
# it stops is one that stalled out, not one that quietly finished early -
# treat those as non-convergence and drop the data point.
RMS_CONVERGED_THRESHOLD = 1e-3


def run_xfoil(shape_file: Path, reynolds: float, alpha: float, timeout: float = 15):
    """Run one XFoil analysis: a shape at one angle of attack, one Reynolds number.

    Returns a dict {alpha, cl, cd, cm} on success, or None if XFoil never
    converged for this combination (this happens for real - some shapes
    at some angles just don't have a stable answer, and we drop those
    rows from the training set rather than pretending we have one).
    """
    script = f"""LOAD {shape_file}
PANE
OPER
VISC {reynolds}
ITER 100
ALFA {alpha}
QUIT
"""
    try:
        # On Windows this finds xfoil.exe as long as its folder is on your
        # PATH. Only data generation needs XFoil - predict.py does not.
        result = subprocess.run(
            ["xfoil"],
            input=script,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = result.stdout
    except subprocess.TimeoutExpired as e:
        output = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or "")

    matches = RESULT_PATTERN.findall(output)
    if not matches:
        return None

    # XFoil re-prints this block on every solver iteration; the last one
    # in the output is its final answer for this angle of attack - but
    # only trust it if the residual actually converged.
    rms, a, cl, cm, cd = matches[-1]
    if float(rms) > RMS_CONVERGED_THRESHOLD:
        return None

    return {"alpha": float(a), "cl": float(cl), "cd": float(cd), "cm": float(cm)}


def shape_to_dat_file(xu, yu, xl, yl, path: Path, name: str = "shape"):
    """Write (xu, yu, xl, yl) coordinate arrays out in Selig format: one
    continuous loop starting at the trailing edge, over the top surface,
    around the leading edge, along the bottom surface, back to the
    trailing edge. This is the format XFoil's LOAD command expects.
    """
    with open(path, "w") as f:
        f.write(f"{name}\n")
        for x, y in zip(xu[::-1], yu[::-1]):
            f.write(f"{x:.6f} {y:.6f}\n")
        for x, y in zip(xl[1:], yl[1:]):
            f.write(f"{x:.6f} {y:.6f}\n")


if __name__ == "__main__":
    from naca import naca_4digit

    xu, yu, xl, yl = naca_4digit(m=0.02, p=0.4, t=0.12, num_points=60)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".dat", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    shape_to_dat_file(xu, yu, xl, yl, tmp_path, name="naca2412-like")

    result = run_xfoil(tmp_path, reynolds=200_000, alpha=5.0)
    print("Result:", result)

    tmp_path.unlink()
