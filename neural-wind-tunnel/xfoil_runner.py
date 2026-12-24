"""Drive XFoil by piping commands to it.

It crashes headless when trying to plot, but only after printing results,
so we read the output and ignore the crash.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

# One XFoil iteration block. rms is captured because XFoil prints a block even
# when not converging, so the last one may not be valid.
RESULT_PATTERN = re.compile(
    r"rms:\s*([\d.E+-]+).*\n"
    r".*a\s*=\s*([-\d.]+)\s+CL\s*=\s*([-\d.]+)\s*\n"
    r"\s*Cm\s*=\s*([-\d.]+)\s+CD\s*=\s*([-\d.]+)"
)

# Runs still above this residual have stalled.
RMS_CONVERGED_THRESHOLD = 1e-3


def run_xfoil(shape_file: Path, reynolds: float, alpha: float, timeout: float = 15):
    """Analyze one shape at one angle. Returns None if XFoil didn't converge."""
    script = f"""LOAD {shape_file}
PANE
OPER
VISC {reynolds}
ITER 100
ALFA {alpha}
QUIT
"""
    try:
        # xfoil must be on PATH.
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

    # The last block is XFoil's final answer.
    rms, a, cl, cm, cd = matches[-1]
    if float(rms) > RMS_CONVERGED_THRESHOLD:
        return None

    return {"alpha": float(a), "cl": float(cl), "cd": float(cd), "cm": float(cm)}


def shape_to_dat_file(xu, yu, xl, yl, path: Path, name: str = "shape"):
    """Write coordinates as a Selig-format loop, which XFoil's LOAD expects."""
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
