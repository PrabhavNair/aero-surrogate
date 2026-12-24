"""Train the surrogate model on dataset_train.csv.

Loads the XFoil-generated dataset, normalizes it, splits off a held-out
validation set (rows the model never trains on, used only to check it's
actually learning general patterns rather than memorizing), then runs
the gradient descent loop described conceptually before this file: for
each batch, predict, measure how wrong with MSE loss, nudge every weight
a small step toward less-wrong, repeat.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model import INPUT_FEATURES, OUTPUT_TARGETS, SurrogateModel

# Paths relative to this file, so it works no matter which folder you run
# it from (e.g. VS Code's terminal opened at a parent folder).
HERE = Path(__file__).resolve().parent
DATASET_PATH = HERE / "dataset_train.csv"
MODEL_OUT_PATH = HERE / "surrogate_model.pt"
NORM_STATS_PATH = HERE / "norm_stats.json"
LOSS_PLOT_PATH = HERE / "training_loss.png"

VAL_FRACTION = 0.15
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 200
SEED = 0


def load_dataset(path: Path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in INPUT_FEATURES] for r in rows], dtype=np.float32)
    y = np.array([[float(r[c]) for c in OUTPUT_TARGETS] for r in rows], dtype=np.float32)
    return X, y


def normalize(X, y):
    """Rescale every column to roughly mean 0, std 1. Returns the
    normalized arrays plus the stats needed to undo this later."""
    x_mean, x_std = X.mean(axis=0), X.std(axis=0)
    y_mean, y_std = y.mean(axis=0), y.std(axis=0)
    X_norm = (X - x_mean) / x_std
    y_norm = (y - y_mean) / y_std
    stats = {
        "x_mean": x_mean.tolist(),
        "x_std": x_std.tolist(),
        "y_mean": y_mean.tolist(),
        "y_std": y_std.tolist(),
    }
    return X_norm, y_norm, stats


def train():
    X, y = load_dataset(DATASET_PATH)
    print(f"Loaded {len(X)} rows")

    X, y, stats = normalize(X, y)
    with open(NORM_STATS_PATH, "w") as f:
        json.dump(stats, f, indent=2)

    # Shuffle, then split off a validation set the model never trains on.
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    n_val = int(len(X) * VAL_FRACTION)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train = torch.tensor(X[train_idx])
    y_train = torch.tensor(y[train_idx])
    X_val = torch.tensor(X[val_idx])
    y_val = torch.tensor(y[val_idx])
    print(f"Train rows: {len(X_train)}, validation rows: {len(X_val)}")

    model = SurrogateModel()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_losses, val_losses = [], []

    for epoch in range(NUM_EPOCHS):
        model.train()
        perm = torch.randperm(len(X_train))
        epoch_loss = 0.0

        for start in range(0, len(X_train), BATCH_SIZE):
            batch_idx = perm[start : start + BATCH_SIZE]
            X_batch, y_batch = X_train[batch_idx], y_train[batch_idx]

            prediction = model(X_batch)
            loss = loss_fn(prediction, y_batch)

            optimizer.zero_grad()  # clear old gradients from the last batch
            loss.backward()  # compute how much each weight contributed to the error
            optimizer.step()  # nudge every weight a small step to reduce it

            epoch_loss += loss.item() * len(batch_idx)

        train_loss = epoch_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(
                f"epoch {epoch + 1:>4}/{NUM_EPOCHS}  "
                f"train_loss={train_loss:.5f}  val_loss={val_loss:.5f}"
            )

    torch.save(model.state_dict(), MODEL_OUT_PATH)
    print(f"\nSaved trained model to {MODEL_OUT_PATH}")

    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="train loss")
    plt.plot(val_losses, label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("MSE loss (normalized units)")
    plt.yscale("log")
    plt.title("Training progress")
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=120)
    print(f"Saved loss curve to {LOSS_PLOT_PATH}")


if __name__ == "__main__":
    train()
