"""04 — Multi-layer perceptron on Fashion-MNIST.

A clean MLP that gets ~89-90% test accuracy in a few epochs.

Run:
    python 04_mlp/train.py
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils.common import set_seed, get_device, count_params


class MLP(nn.Module):
    def __init__(self, in_features: int = 784, hidden: int = 256, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def get_loaders(data_dir: str, batch_size: int = 128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),  # Fashion-MNIST mean/std
    ])
    train_ds = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    val_ds = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True),
    )


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool) -> tuple[float, float]:
    if train:
        model.train()
    else:
        model.eval()

    total_loss, correct, seen = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += xb.size(0)
    return total_loss / seen, correct / seen


def main() -> None:
    set_seed(42)
    device = get_device()
    print("device:", device)

    train_loader, val_loader = get_loaders("./_data", batch_size=128)

    model = MLP().to(device)
    print("params:", count_params(model))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    epochs = 8
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
              f" | val loss {va_loss:.4f} acc {va_acc:.3f}")

    # save weights
    os.makedirs("./_checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "./_checkpoints/mlp_fashionmnist.pt")
    print("\nSaved -> _checkpoints/mlp_fashionmnist.pt")


if __name__ == "__main__":
    main()
