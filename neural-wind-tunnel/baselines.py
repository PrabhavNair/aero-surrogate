# Compare the surrogate against simpler models on the same 60 unseen airfoils
# that evaluate.py uses. Every model sees only the training shapes; anything
# that needs tuning (early stopping, XGBoost depth, k for nearest neighbors)
# is tuned on a validation split of those training shapes, never on the test set.
#
# usage (from neural-wind-tunnel/): python baselines.py

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from model import OUTPUT_TARGETS, SurrogateModel
from train import load_dataset, BATCH_SIZE, LEARNING_RATE, NUM_EPOCHS

HERE = Path(__file__).resolve().parent
TEST_FRACTION = 0.15   # same as evaluate.py, so the test shapes are identical
VAL_FRACTION = 0.15    # of the training shapes, for tuning only
SEED = 0
PATIENCE = 20
ENSEMBLE_SEEDS = [0, 1, 2, 3, 4]


def r2(y, p):
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def shape_groups(X):
    keys = np.round(X[:, :3], 6)   # m, p, t identify the airfoil
    _, g = np.unique(keys, axis=0, return_inverse=True)
    return g.ravel()


def split_by_shape(groups, fraction, seed):
    shapes = np.unique(groups)
    rng = np.random.default_rng(seed)
    held = rng.choice(shapes, size=int(len(shapes) * fraction), replace=False)
    return np.isin(groups, held)


def score(y, pred):
    return {name: {"mae": float(np.abs(pred[:, j] - y[:, j]).mean()),
                   "r2": float(r2(y[:, j], pred[:, j]))}
            for j, name in enumerate(OUTPUT_TARGETS)}


class Scaler:
    def __init__(self, X, y):
        self.xm, self.xs = X.mean(0), X.std(0)
        self.ym, self.ys = y.mean(0), y.std(0)

    def x(self, X):
        return torch.tensor((X - self.xm) / self.xs, dtype=torch.float32)

    def y(self, y):
        return torch.tensor((y - self.ym) / self.ys, dtype=torch.float32)

    def unscale(self, p):
        return p * self.ys + self.ym


def train_mlp(sc, X_fit, y_fit, seed, X_val=None, y_val=None):
    """Same setup as train.py. With a validation set, stop once val loss
    hasn't improved for PATIENCE epochs and keep the best weights."""
    torch.manual_seed(seed)
    model = SurrogateModel()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    Xt, yt = sc.x(X_fit), sc.y(y_fit)
    if X_val is not None:
        Xv, yv = sc.x(X_val), sc.y(y_val)
    best, best_state, bad, best_epoch = float("inf"), None, 0, NUM_EPOCHS

    for epoch in range(NUM_EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            loss = loss_fn(model(Xt[b]), yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()

        if X_val is None:
            continue
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xv), yv).item()
        if val < best:
            best, bad, best_epoch = val, 0, epoch + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch   # epoch whose weights were kept


def predict_mlp(model, sc, X):
    with torch.no_grad():
        return sc.unscale(model(sc.x(X)).numpy())


def main():
    X, y = load_dataset(HERE / "dataset_train.csv")
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)
    groups = shape_groups(X)

    test = split_by_shape(groups, TEST_FRACTION, SEED)
    X_tr, y_tr, g_tr = X[~test], y[~test], groups[~test]
    X_te, y_te = X[test], y[test]

    val = split_by_shape(g_tr, VAL_FRACTION, SEED + 1)
    X_fit, y_fit = X_tr[~val], y_tr[~val]
    X_val, y_val = X_tr[val], y_tr[val]

    print(f"shapes: {len(np.unique(g_tr))} train ({len(np.unique(g_tr[val]))} of them for validation), "
          f"{len(np.unique(groups[test]))} test | rows: {len(X_tr)} train, {len(X_te)} test\n")

    sc = Scaler(X_tr, y_tr)   # training shapes only
    results, notes = {}, {}

    # 1. the current model, exactly as evaluate.py trains it
    t = time.time()
    m, _ = train_mlp(sc, X_tr, y_tr, SEED)
    results[f"MLP (current, {NUM_EPOCHS} epochs)"] = score(y_te, predict_mlp(m, sc, X_te))
    print(f"MLP done ({time.time() - t:.0f}s)")

    # 2. same network with early stopping
    t = time.time()
    m, stopped = train_mlp(sc, X_fit, y_fit, SEED, X_val, y_val)
    results["MLP + early stopping"] = score(y_te, predict_mlp(m, sc, X_te))
    notes["MLP + early stopping"] = f"best weights from epoch {stopped}"
    print(f"MLP + early stopping done, best epoch {stopped} ({time.time() - t:.0f}s)")

    # 3. ensemble: 5 early-stopped networks, predictions averaged
    t = time.time()
    preds, stops = [], []
    for s in ENSEMBLE_SEEDS:
        m, stopped = train_mlp(sc, X_fit, y_fit, s, X_val, y_val)
        preds.append(predict_mlp(m, sc, X_te))
        stops.append(stopped)
    results["5-seed MLP ensemble"] = score(y_te, np.mean(preds, axis=0))
    notes["5-seed MLP ensemble"] = f"best epochs {stops}"
    print(f"ensemble done ({time.time() - t:.0f}s)")

    # 4. XGBoost, one model per output, depth/size picked on validation shapes
    t = time.time()
    pred = np.zeros_like(y_te)
    chosen = {}
    for j, name in enumerate(OUTPUT_TARGETS):
        best = None
        for depth in (4, 6, 8, 10, 12):
            for n in (300, 800, 1500, 3000):
                xgb = XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05,
                                   subsample=0.8, random_state=SEED)
                xgb.fit(X_fit, y_fit[:, j])
                err = np.abs(xgb.predict(X_val) - y_val[:, j]).mean()
                if best is None or err < best[0]:
                    best = (err, depth, n)
        _, depth, n = best
        chosen[name] = f"depth {depth}, {n} trees"
        xgb = XGBRegressor(n_estimators=n, max_depth=depth, learning_rate=0.05,
                           subsample=0.8, random_state=SEED)
        xgb.fit(X_tr, y_tr[:, j])
        pred[:, j] = xgb.predict(X_te)
    results["XGBoost"] = score(y_te, pred)
    notes["XGBoost"] = "; ".join(f"{k}: {v}" for k, v in chosen.items())
    print(f"XGBoost done ({time.time() - t:.0f}s)")

    # 5. nearest-neighbor interpolation on normalized inputs, k picked on validation
    Xn = lambda A: (A - sc.xm) / sc.xs
    best = None
    for k in (1, 3, 5, 10, 20):
        knn = KNeighborsRegressor(n_neighbors=k, weights="distance").fit(Xn(X_fit), y_fit)
        err = np.abs(knn.predict(Xn(X_val)) - y_val).mean()
        if best is None or err < best[0]:
            best = (err, k)
    k = best[1]
    knn = KNeighborsRegressor(n_neighbors=k, weights="distance").fit(Xn(X_tr), y_tr)
    results["Nearest-neighbor interpolation"] = score(y_te, knn.predict(Xn(X_te)))
    notes["Nearest-neighbor interpolation"] = f"k = {k}"

    # table
    print(f"\n{'model':34s} {'CL MAE':>8s} {'CL R2':>7s} {'CD MAE':>8s} {'CD R2':>7s}")
    for name, r in results.items():
        cl, cd = r[OUTPUT_TARGETS[0]], r[OUTPUT_TARGETS[1]]
        print(f"{name:34s} {cl['mae']:8.4f} {cl['r2']:7.3f} {cd['mae']:8.5f} {cd['r2']:7.3f}")
    print()
    for name, n in notes.items():
        print(f"{name}: {n}")

    with open(HERE / "baselines.json", "w") as f:
        json.dump({"results": results, "notes": notes,
                   "test_shapes": int(len(np.unique(groups[test]))),
                   "test_rows": int(len(X_te))}, f, indent=2)
    print("\nsaved baselines.json")


if __name__ == "__main__":
    main()
