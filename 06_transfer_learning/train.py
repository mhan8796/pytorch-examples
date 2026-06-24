"""06 — Transfer learning with a pretrained ResNet18.

Fine-tune on a small custom dataset. The example auto-creates a toy
2-class image dataset on disk the first time you run it.

Run:
    python 06_transfer_learning/train.py

For your own data, point `data_dir` at a folder laid out like:
    data_dir/train/cat/*.jpg
    data_dir/train/dog/*.jpg
    data_dir/val/cat/*.jpg
    data_dir/val/dog/*.jpg
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import shutil
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from utils.common import set_seed, get_device, count_params


# --- Toy dataset (Hugging Face hosted 'cats_vs_dogs' is too big; use a smaller stand-in) ---
def prepare_demo_data(data_dir: str) -> None:
    """Create a tiny synthetic 2-class image folder if nothing exists.

    Generates 80 train / 20 val images of random colored squares per class.
    Good enough to verify the pipeline end-to-end.
    """
    from PIL import Image
    import numpy as np

    root = Path(data_dir)
    if (root / "train").exists() and (root / "val").exists():
        # only count if it actually has files
        if any((root / "train").rglob("*.jpg")):
            return

    rng = np.random.default_rng(0)
    for split, n in [("train", 80), ("val", 20)]:
        for cls_idx, cls in enumerate(["alpha", "beta"]):
            cls_dir = root / split / cls
            cls_dir.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                color = (255 if cls_idx == 0 else 0,
                         rng.integers(0, 255),
                         rng.integers(0, 255))
                arr = np.zeros((64, 64, 3), dtype=np.uint8)
                arr[:, :] = color
                Image.fromarray(arr).save(cls_dir / f"{i:03d}.jpg")


def get_loaders(data_dir: str, batch_size: int = 32):
    train_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tfm)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tfm)
    print("classes:", train_ds.classes)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True),
        DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True),
    )


def build_resnet18(n_classes: int) -> nn.Module:
    # Newer torchvision API; falls back automatically.
    weights = models.ResNet18_Weights.DEFAULT if hasattr(models, "ResNet18_Weights") else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, n_classes)
    return model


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

    data_dir = "./_data/transfer_demo"
    prepare_demo_data(data_dir)
    train_loader, val_loader = get_loaders(data_dir, batch_size=32)

    model = build_resnet18(n_classes=2).to(device)
    print("params:", count_params(model))

    # Lower LR for the backbone, higher for the new head — common pattern.
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.SGD([
        {"params": backbone_params, "lr": 1e-4},
        {"params": head_params,     "lr": 1e-2},
    ], momentum=0.9, weight_decay=5e-4)

    loss_fn = nn.CrossEntropyLoss()
    epochs = 3
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, optimizer, device, train=False)
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
              f" | val loss {va_loss:.4f} acc {va_acc:.3f}")


if __name__ == "__main__":
    main()
