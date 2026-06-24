# 07 — Char-level LSTM

Tiny character-level language model trained on Pride & Prejudice (auto-downloaded
from Project Gutenberg on first run). Generates text one character at a time with
temperature sampling.

```bash
python train.py
```

You'll see a short sample at the end of training — gibberish early on, vaguely
Jane-Austen-ish by epoch 5.

**Pairs with**: https://pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html
