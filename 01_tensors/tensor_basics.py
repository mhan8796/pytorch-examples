"""01 — Tensor basics.

Run:
    python 01_tensors/tensor_basics.py

Covers: creation, dtype/device, ops, indexing, broadcasting, autograd.
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import torch
from utils.common import set_seed, get_device


def main() -> None:
    set_seed(0)
    device = get_device()
    print(f"Using device: {device}")
    print(f"PyTorch version: {torch.__version__}\n")

    # --- Creation -----------------------------------------------------------
    a = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)
    b = torch.zeros(2, 3)
    c = torch.ones(2, 3) * 7
    d = torch.randn(3, 4)               # standard normal
    e = torch.arange(0, 10, step=2)     # like Python range
    f = torch.linspace(0.0, 1.0, steps=5)

    print("a:", a.shape, a.dtype, a.device)
    print("zeros b:", b)
    print("randn d[0]:", d[0])
    print("arange e:", e)
    print("linspace f:", f)

    # --- Move to GPU (or whatever device) -----------------------------------
    a = a.to(device)
    print("\nMoved a to", a.device)

    # --- Indexing & slicing (NumPy-like) ------------------------------------
    x = torch.arange(12).reshape(3, 4)
    print("\nx:\n", x)
    print("x[0]:", x[0])
    print("x[:, 1:3]:\n", x[:, 1:3])
    print("boolean mask (x > 5):", x[x > 5])

    # --- Element-wise ops ---------------------------------------------------
    u = torch.ones(3, 3)
    v = torch.ones(3, 3)
    print("\nadd:", u + v)
    print("mul:", u * v)
    print("matmul:", u @ v)

    # --- Broadcasting -------------------------------------------------------
    col = torch.tensor([[1.0], [2.0], [3.0]])     # (3, 1)
    row = torch.tensor([[10.0, 20.0, 30.0]])       # (1, 3)
    print("\nbroadcast col + row:\n", col + row)   # (3, 3)

    # --- Reshape / view / permute -------------------------------------------
    img = torch.randn(2, 3, 32, 32)                # NCHW batch
    flat = img.view(2, -1)                         # (2, 3*32*32)
    nhwc = img.permute(0, 2, 3, 1)                 # NHWC
    print("\nimg", img.shape, "-> flat", flat.shape, "-> nhwc", nhwc.shape)

    # --- Autograd -----------------------------------------------------------
    w = torch.randn(3, requires_grad=True)
    loss = (w ** 2).sum()
    loss.backward()
    print("\ngradient of sum(w^2) wrt w:", w.grad)  # should be 2w

    # --- No-grad context for inference --------------------------------------
    with torch.no_grad():
        inferred = (w * 2).detach()
    print("inferred (no grad):", inferred)


if __name__ == "__main__":
    main()
