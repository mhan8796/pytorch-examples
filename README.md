# PyTorch Examples & Tutorials

A curated, progressive set of PyTorch examples — start at the top, work your way down.

## Setup

```bash
# Recommended: a fresh virtualenv
python -m venv .venv && source .venv/bin/activate

# Install
pip install torch torchvision matplotlib numpy
```

> Tip: pick the torch wheel that matches your platform — see https://pytorch.org/get-started/locally/

## Roadmap

| # | Folder | What you'll learn |
|---|---|---|
| 01 | `01_tensors/` | Tensor creation, ops, indexing, GPU, autograd basics |
| 02 | `02_linear_regression/` | End-to-end regression with `nn.Module`, loss, optimizer |
| 03 | `03_logistic_regression/` | Binary classification + sigmoid + BCE loss |
| 04 | `04_mlp/` | Multi-layer perceptron on Fashion-MNIST |
| 05 | `05_cnn/` | Convolutional network on CIFAR-10 |
| 06 | `06_transfer_learning/` | Fine-tune a pretrained ResNet18 |
| 07 | `07_rnn/` | LSTM for character-level text generation |

Each example is self-contained: `python train.py` runs it.

## Conventions used across examples

- `utils/common.py` — shared `set_seed`, `get_device`, plotting helpers.
- Models inherit from `nn.Module`.
- Training loops follow the same shape: `for epoch in range(E): for x, y in loader: ...`
- Always call `model.eval()` / `torch.no_grad()` at inference.

## Running any example

```bash
cd 02_linear_regression
python train.py
```

GPU will be used automatically if available.

## Where to go next

- Official tutorials: https://pytorch.org/tutorials/
- `torch.nn` reference: https://pytorch.org/docs/stable/nn.html
- For research-y stuff, check out PyTorch Lightning (https://lightning.ai) which wraps these patterns in a cleaner trainer API.
