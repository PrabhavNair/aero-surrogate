"""Generate the neural network's training dataset.

The idea from task 1: instead of needing thousands of real hand-designed
airfoils, we pick random combinations of the 3 NACA parameters (m, p, t),
generate a valid shape from each instantly, and ask XFoil for real
lift/drag numbers at a range of angles of attack. Do that enough times
and we have a dataset relating "shape + angle" to "real aerodynamic
result" - exactly what the neural network needs to learn from.
"""

import csv
import tempfile
import time
from pathlib import Path

import numpy as np

from naca import naca_4digit
from xfoil_runner import run_xfoil, shape_to_dat_file

# --- Parameter ranges we sample shapes from -------------------------------
# These aren't arbitrary - they're chosen to stay within what the NACA
# 4-digit formula and XFoil's model both handle sensibly:
M_RANGE = (0.0, 0.06)   # max camber: 0% (symmetric) to 6% (strongly cambered)
P_RANGE = (0.2, 0.6)    # camber location: 20%-60% of the chord
T_RANGE = (0.06, 0.18)  # thickness: 6% (thin/racy) to 18% (thick)

# Angles of attack to sweep for every shape. Kept within the range where
# XFoil's viscous model is actually trustworthy (see task 3 notes) -
# genuinely non-convergent or deep-stall points still get dropped
# automatically by run_xfoil's convergence check either way.
ALPHAS = list(range(-6, 15, 2))  # -6, -4, ..., 14

REYNOLDS = 200_000  # fixed for now - see note at the bottom of this file


def sample_shape_params(rng: np.random.Generator):
    """Pick one random (m, p, t) combination from the ranges above."""
    m = rng.uniform(*M_RANGE)
    p = rng.uniform(*P_RANGE)
    t = rng.uniform(*T_RANGE)
    return m, p, t


def generate_dataset(n_shapes: int, out_path: Path, seed: int = 0):
    rng = np.random.default_rng(seed)

    rows = []
    n_success = 0
    n_failed = 0
    t0 = time.time()

    for i in range(n_shapes):
        m, p, t = sample_shape_params(rng)
        xu, yu, xl, yl = naca_4digit(m=m, p=p, t=t, num_points=60)

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".dat", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
        shape_to_dat_file(xu, yu, xl, yl, tmp_path)

        for alpha in ALPHAS:
            result = run_xfoil(tmp_path, reynolds=REYNOLDS, alpha=alpha)
            if result is None:
                n_failed += 1
                continue
            rows.append(
                {
                    "m": m,
                    "p": p,
                    "t": t,
                    "alpha": result["alpha"],
                    "reynolds": REYNOLDS,
                    "cl": result["cl"],
                    "cd": result["cd"],
                    "cm": result["cm"],
                }
            )
            n_success += 1

        tmp_path.unlink()

        if (i + 1) % 25 == 0 or (i + 1) == n_shapes:
            elapsed = time.time() - t0
            print(
                f"  shape {i + 1}/{n_shapes} done "
                f"({n_success} rows so far, {n_failed} non-converged, "
                f"{elapsed:.1f}s elapsed)"
            )

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["m", "p", "t", "alpha", "reynolds", "cl", "cd", "cm"]
        )
        writer.writeheader()
        writer.writerows(rows)

    print(
        f"\nDone: {n_success} usable rows, {n_failed} dropped "
        f"(non-converged), written to {out_path}"
    )
    return rows


if __name__ == "__main__":
    # This is the exact call that produced dataset_train.csv. Rerunning it
    # overwrites that file (takes ~5-6 min and needs XFoil installed).
    HERE = Path(__file__).resolve().parent
    generate_dataset(n_shapes=400, out_path=HERE / "dataset_train.csv", seed=42)

# Note on Reynolds number: it's fixed at 200,000 for this first version to
# keep things simple. In reality your physical wind tunnel's Reynolds
# number depends on airspeed and model size, and will vary between runs -
# so this is a real simplification to revisit once the physical tunnel
# exists and we know what Re range it actually operates in. For now the
# model only has to predict "at this one representative test speed."
