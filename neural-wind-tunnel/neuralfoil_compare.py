# Compare against NeuralFoil, a published neural network for airfoil lift/drag
# (Sharpe, MIT; part of AeroSandbox), on the same 60 unseen airfoils as
# evaluate.py and baselines.py. NeuralFoil was trained on its own XFoil data,
# not this dataset, so it's a zero-shot comparison.
#
# usage (from neural-wind-tunnel/): python neuralfoil_compare.py

import json
import time
from pathlib import Path

import neuralfoil as nf
import numpy as np

from baselines import SEED, TEST_FRACTION, score, shape_groups, split_by_shape
from model import OUTPUT_TARGETS
from naca import naca_4digit
from train import load_dataset

HERE = Path(__file__).resolve().parent
REYNOLDS = 200_000     # same as build_dataset.py
N_CRIT = 9             # XFoil's default, which build_dataset.py uses
MODEL_SIZES = ["large", "xlarge"]


def selig_coords(m, p, t):
    # same loop order xfoil_runner.shape_to_dat_file writes for XFoil:
    # upper surface trailing edge -> leading edge, then lower surface back
    xu, yu, xl, yl = naca_4digit(m, p, t, num_points=100)
    x = np.concatenate([xu[::-1], xl[1:]])
    y = np.concatenate([yu[::-1], yl[1:]])
    return np.column_stack([x, y])


def main():
    X, y = load_dataset(HERE / "dataset_train.csv")
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    groups = shape_groups(X)
    test = split_by_shape(groups, TEST_FRACTION, SEED)
    X_te, y_te, g_te = X[test], y[test], groups[test]
    print(f"{len(np.unique(g_te))} test shapes, {len(X_te)} rows\n")

    results, timing = {}, {}
    for size in MODEL_SIZES:
        pred = np.zeros_like(y_te)
        conf = np.zeros(len(X_te))
        t0 = time.perf_counter()
        for g in np.unique(g_te):
            rows = np.where(g_te == g)[0]
            m, p, t = X_te[rows[0], :3]
            out = nf.get_aero_from_coordinates(
                coordinates=selig_coords(m, p, t),
                alpha=X_te[rows, 3],
                Re=REYNOLDS,
                n_crit=N_CRIT,
                model_size=size,
            )
            pred[rows, 0] = out["CL"]
            pred[rows, 1] = out["CD"]
            conf[rows] = out["analysis_confidence"]
        elapsed = time.perf_counter() - t0
        name = f"NeuralFoil ({size})"
        results[name] = score(y_te, pred)
        timing[name] = {"ms_per_prediction": 1000 * elapsed / len(X_te),
                        "mean_confidence": float(conf.mean())}
        print(f"{name} done ({elapsed:.1f}s)")

    # pull in the baselines table if it exists, for one combined view
    table = {}
    bl = HERE / "baselines.json"
    if bl.exists():
        table.update(json.loads(bl.read_text())["results"])
    table.update(results)

    print(f"\n{'model':34s} {'CL MAE':>8s} {'CL R2':>7s} {'CD MAE':>8s} {'CD R2':>7s}")
    for name, r in table.items():
        cl, cd = r[OUTPUT_TARGETS[0]], r[OUTPUT_TARGETS[1]]
        print(f"{name:34s} {cl['mae']:8.4f} {cl['r2']:7.3f} {cd['mae']:8.5f} {cd['r2']:7.3f}")
    print()
    for name, tm in timing.items():
        print(f"{name}: {tm['ms_per_prediction']:.3f} ms per prediction (batched per shape), "
              f"mean analysis confidence {tm['mean_confidence']:.2f}")

    with open(HERE / "neuralfoil.json", "w") as f:
        json.dump({"results": results, "timing": timing,
                   "test_shapes": int(len(np.unique(g_te))), "test_rows": int(len(X_te))}, f, indent=2)
    print("\nsaved neuralfoil.json")


if __name__ == "__main__":
    main()
