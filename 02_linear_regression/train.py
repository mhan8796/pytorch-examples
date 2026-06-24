"""02 — Linear regression from scratch.

Generate synthetic data y = 3x + 2 + noise, fit a tiny linear model.
Demonstrates the canonical training loop.

Run:
    python 02_linear_regression/train.py
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils.common import set_seed, get_device


class LinearRegression(nn.Module):
    def __init__(self, in_features: int = 1, out_features: int = 1) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def make_data(n: int = 1000) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=(n, 1)).astype(np.float32)
    noise = rng.normal(0.0, 0.3, size=(n, 1)).astype(np.float32)
    y = 3.0 * x + 2.0 + noise
    return torch.from_numpy(x), torch.from_numpy(y)


def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.size(0)
        count += xb.size(0)
    return total / count


@torch.no_grad()
def evaluate(model, loader, loss_fn, device) -> float:
    model.eval()
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        total += loss_fn(model(xb), yb).item() * xb.size(0)
        count += xb.size(0)
    return total / count


def main() -> None:
    set_seed(42)
    device = get_device()
    print("device:", device)

    x, y = make_data(n=2000)

    # 80/20 train/val split
    n_train = int(0.8 * len(x))
    train_ds = TensorDataset(x[:n_train], y[:n_train])
    val_ds = TensorDataset(x[n_train:], y[n_train:])

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=64)

    model = LinearRegression().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loss_fn = nn.MSELoss()

    epochs = 50
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        if epoch % 10 == 0 or epoch == 1:
            w, b = model.linear.weight.item(), model.linear.bias.item()
            print(f"epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
                  f" | w={w:.3f} b={b:.3f}")

    # Should be close to w≈3, b≈2
    print("\nFinal weights:", dict(model.named_parameters()))


if __name__ == "__main__":
    main()
