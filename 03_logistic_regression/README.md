# 03 — Logistic regression

Binary classification on a synthetic two-moons dataset. Uses `BCEWithLogitsLoss`
(stable — don't pair a sigmoid + BCE; pair logits + BCE).

```bash
python train.py
```

Linear model on moons tops out around 80–85% accuracy — a great motivator
for swapping in an MLP (see example 04).

**Pairs with**: https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html
