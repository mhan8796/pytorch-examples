"""03 — Logistic regression (binary classification).

Two-moons dataset, fit a linear classifier and watch it struggle.
Just to show the full pipeline — try replacing the model with an MLP (example 04).

Run:
    python 03_logistic_regression/train.py
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils.common import set_seed, get_device


class LogisticRegression(nn.Module):
    def __init__(self, in_features: int, out_features: int = 1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BCEWithLogitsLoss takes raw logits, so no sigmoid here.
        return self.linear(x)


def make_two_moons(n: int = 1000, noise: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Cheap 'two moons' generator (no sklearn dep)."""
    rng = np.random.default_rng(0)
    half = n // 2
    theta = rng.uniform(0, np.pi, size=half)
    moon0 = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    moon1 = np.stack([1 - np.cos(theta), 1 - np.sin(theta) - 0.5], axis=1)
    X = np.concatenate([moon0, moon1], axis=0)
    X += rng.normal(0, noise, size=X.shape)
    y = np.concatenate([np.zeros(half), np.ones(half)]).astype(np.int64)
    # shuffle
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def main() -> None:
    set_seed(42)
    device = get_device()
    print("device:", device)

    X, y = make_two_moons(n=1200)
    X = X.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    n_train = int(0.8 * len(X))
    train_ds = TensorDataset(torch.from_numpy(X[:n_train]), torch.from_numpy(y[:n_train]))
    val_ds = TensorDataset(torch.from_numpy(X[n_train:]), torch.from_numpy(y[n_train:]))

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128)

    model = LogisticRegression(in_features=2).to(device)
    # BCEWithLogitsLoss is numerically more stable than BCE + sigmoid.
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    epochs = 30
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # quick eval
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = (torch.sigmoid(model(xb)) > 0.5).float()
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        acc = correct / total
        if epoch == 1 or epoch % 5 == 0:
            print(f"epoch {epoch:02d} | val acc {acc:.3f}")

    print(f"\nFinal val accuracy: {acc:.3f}  (linear classifier on moons — expect ~80–85%)")


if __name__ == "__main__":
    main()
