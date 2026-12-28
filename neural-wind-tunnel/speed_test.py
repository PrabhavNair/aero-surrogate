# How much faster is the surrogate than XFoil?
# Times 100,000 surrogate predictions in one batch, 1,000 one-at-a-time calls
# through predict(), and a sample of real XFoil runs at the dataset's settings.
# The XFoil time for 100,000 runs is extrapolated from the sample's median.
#
# usage (from neural-wind-tunnel/, xfoil on PATH): python speed_test.py

import json
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from naca import naca_4digit
from predict import TRAINED_RANGES, _load, predict
from xfoil_runner import run_xfoil, shape_to_dat_file

HERE = Path(__file__).resolve().parent
N_BATCH = 100_000
N_SINGLE = 1_000
N_XFOIL = 30
REYNOLDS = 200_000   # same as build_dataset.py
SEED = 0


def random_inputs(n, rng):
    cols = [rng.uniform(*TRAINED_RANGES[k], size=n) for k in ("m", "p", "t", "alpha")]
    return np.column_stack(cols).astype(np.float32)


def main():
    rng = np.random.default_rng(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model, stats = _load()

    # 1. one batch of 100,000 predictions (best of 5, after a warm-up)
    X = random_inputs(N_BATCH, rng)
    xn = torch.tensor((X - stats["x_mean"]) / stats["x_std"])
    with torch.no_grad():
        model(xn[:1000])
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            y = model(xn).numpy() * stats["y_std"] + stats["y_mean"]
            times.append(time.perf_counter() - t0)
    batch_s = min(times)
    print(f"surrogate, {N_BATCH:,} predictions in one batch: {batch_s:.3f} s "
          f"({1e6 * batch_s / N_BATCH:.2f} µs each)")

    # 2. one at a time through predict(), the way the agent calls it
    Xs = random_inputs(N_SINGLE, rng)
    predict(*Xs[0])
    t0 = time.perf_counter()
    for row in Xs:
        predict(*row)
    single_ms = 1000 * (time.perf_counter() - t0) / N_SINGLE
    print(f"surrogate, one at a time via predict(): {single_ms:.3f} ms each")

    result = {"batch_n": N_BATCH, "batch_s": batch_s, "single_call_ms": single_ms}

    # 3. real XFoil runs, same settings as the dataset
    if shutil.which("xfoil") is None:
        print("\nxfoil not found on PATH, skipping the XFoil timing")
    else:
        Xx = random_inputs(N_XFOIL, rng)
        run_times, failed = [], 0
        for m, p, t, a in Xx:
            xu, yu, xl, yl = naca_4digit(m=float(m), p=float(p), t=float(t), num_points=60)
            with tempfile.NamedTemporaryFile(mode="w", suffix=".dat", delete=False) as tmp:
                path = Path(tmp.name)
            shape_to_dat_file(xu, yu, xl, yl, path)
            t0 = time.perf_counter()
            r = run_xfoil(path, reynolds=REYNOLDS, alpha=float(a))
            run_times.append(time.perf_counter() - t0)
            failed += r is None
            path.unlink()
        med = statistics.median(run_times)
        est_h = med * N_BATCH / 3600
        print(f"\nXFoil, {N_XFOIL} runs: median {1000 * med:.0f} ms per run "
              f"({failed} did not converge)")
        print(f"XFoil, {N_BATCH:,} runs: about {est_h:.1f} hours (extrapolated from the median)")
        print(f"\nspeedup: {med / (batch_s / N_BATCH):,.0f}x batched, "
              f"{1000 * med / single_ms:,.0f}x one at a time")
        result.update({"xfoil_runs": N_XFOIL, "xfoil_median_s": med, "xfoil_failed": failed,
                       "xfoil_100k_hours_est": est_h})

    with open(HERE / "speed.json", "w") as f:
        json.dump(result, f, indent=2)
    print("\nsaved speed.json")


if __name__ == "__main__":
    main()
