"""Build training data: random NACA 4-digit shapes run through XFoil."""

import csv
import tempfile
import time
from pathlib import Path

import numpy as np

from naca import naca_4digit
from xfoil_runner import run_xfoil, shape_to_dat_file

# Sampling ranges that both the NACA formula and XFoil handle well.
M_RANGE = (0.0, 0.06)   # max camber
P_RANGE = (0.2, 0.6)    # camber location
T_RANGE = (0.06, 0.18)  # thickness

# Limited to angles where XFoil's viscous model is trustworthy.
ALPHAS = list(range(-6, 15, 2))

REYNOLDS = 200_000  # fixed for v1; revisit once the physical tunnel's Re range is known


def sample_shape_params(rng: np.random.Generator):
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
    # Produced dataset_train.csv. Rerunning overwrites it (~5-6 min, needs XFoil).
    HERE = Path(__file__).resolve().parent
    generate_dataset(n_shapes=400, out_path=HERE / "dataset_train.csv", seed=42)
