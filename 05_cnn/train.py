"""05 — Convolutional network on CIFAR-10.

A small VGG-style CNN. Reaches ~80-85% test accuracy in ~10 epochs on a single GPU.

Run:
    python 05_cnn/train.py

Tip: bump epochs and add learning-rate scheduling for higher accuracy.
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from utils.common import set_seed, get_device, count_params


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 64),    # 32x32
            nn.MaxPool2d(2),     # 16x16
            ConvBlock(64, 128),
            nn.MaxPool2d(2),     # 8x8
            ConvBlock(128, 256),
            nn.MaxPool2d(2),     # 4x4
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # -> (B, 256, 1, 1)
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def get_loaders(data_dir: str, batch_size: int = 128):
    train_tfm = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    val_tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])
    train_ds = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tfm)
    val_ds = datasets.CIFAR10(data_dir, train=False, download=True, transform=val_tfm)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True),
    )


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool) -> tuple[float, float]:
    model.train() if train else model.eval()
    total, correct, seen = 0.0, 0, 0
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
            total += loss.item() * xb.size(0)
            correct += (logits.argmax(1) == yb).sum().item()
            seen += xb.size(0)
    return total / seen, correct / seen


def main() -> None:
    set_seed(42)
    device = get_device()
    print("device:", device)

    train_loader, val_loader = get_loaders("./_data", batch_size=128)

    model = SmallCNN().to(device)
    print("params:", count_params(model))

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
    loss_fn = nn.CrossEntropyLoss()

    epochs = 10
    best = 0.0
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
        scheduler.step()
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
              f" | val loss {va_loss:.4f} acc {va_acc:.3f}")
        if va_acc > best:
            best = va_acc
            os.makedirs("./_checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "./_checkpoints/cnn_cifar10.pt")

    print(f"\nBest val accuracy: {best:.3f}")


if __name__ == "__main__":
    main()
