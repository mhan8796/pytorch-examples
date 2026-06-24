"""07 — LSTM for character-level text generation.

Trains a tiny LSTM on a text corpus and samples new text one character at a time.
Defaults to a small public-domain book (Pride & Prejudice from Project Gutenberg).

Run:
    python 07_rnn/train.py

What you'll see:
    - Loading corpus...
    - Vocab size: ~80
    - Training...
    - epoch 05 | loss 1.42 | sample: "elizabeth"...
"""

from __future__ import annotations

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import urllib.request
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from utils.common import set_seed, get_device, count_params


CORPUS_URL = "https://www.gutenberg.org/files/1342/1342-0.txt"
CORPUS_PATH = Path("./_data/pride_and_prejudice.txt")


def load_corpus() -> str:
    if CORPUS_PATH.exists():
        return CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading corpus...")
    urllib.request.urlretrieve(CORPUS_URL, CORPUS_PATH)
    return CORPUS_PATH.read_text(encoding="utf-8", errors="ignore")


class CharDataset(Dataset):
    """Sliding window over the text. Each item is (input_seq, target_seq)
    where target_seq is input_seq shifted by one character."""

    def __init__(self, text: str, seq_len: int = 80) -> None:
        # Gutenberg header/footer is noisy — strip the obvious bounds.
        start = text.find("*** START OF THE PROJECT GUTENBERG EBOOK")
        end = text.find("*** END OF THE PROJECT GUTENBERG EBOOK")
        text = text[start:end] if start != -1 and end != -1 else text

        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for c, i in self.stoi.items()}
        self.data = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(0, len(self.data) - self.seq_len - 1)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


class CharLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden: int = 256, layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden, num_layers=layers, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, vocab_size)
        self.hidden = hidden
        self.layers = layers

    def forward(self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] | None = None):
        # x: (B, T)
        emb = self.embed(x)                              # (B, T, E)
        out, hidden = self.lstm(emb, hidden)             # (B, T, H)
        logits = self.head(out)                          # (B, T, V)
        return logits, hidden


def generate(model: CharLSTM, ds: CharDataset, seed: str, length: int = 300,
             temperature: float = 0.8, device: torch.device | None = None) -> str:
    device = device or next(model.parameters()).device
    model.eval()
    ids = torch.tensor([[ds.stoi[c] for c in seed]], dtype=torch.long, device=device)
    hidden = None
    out = seed
    for _ in range(length):
        logits, hidden = model(ids, hidden)
        logits = logits[:, -1, :] / max(temperature, 1e-6)
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1)
        ch = ds.itos[int(nxt.item())]
        out += ch
        ids = torch.cat([ids, nxt], dim=1)
    return out


def main() -> None:
    set_seed(42)
    device = get_device()
    print("device:", device)

    text = load_corpus()
    ds = CharDataset(text, seq_len=80)
    print(f"corpus chars: {len(ds.data):,}  vocab size: {len(ds.chars)}")

    loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=2, drop_last=True)

    model = CharLSTM(vocab_size=len(ds.chars)).to(device)
    print("params:", count_params(model))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    loss_fn = nn.CrossEntropyLoss()

    epochs = 5
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits, _ = model(xb)
            # logits: (B, T, V) — flatten for CE
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * xb.size(0)
            seen += xb.size(0)
        print(f"epoch {epoch:02d} | loss {total / seen:.4f}")

        # quick sample
        if epoch == epochs:
            print("\n--- sample ---")
            print(generate(model, ds, seed="The ", length=300, device=device))
            print("--- end ---\n")

    os.makedirs("./_checkpoints", exist_ok=True)
    torch.save({"model": model.state_dict(), "stoi": ds.stoi, "itos": ds.itos},
               "./_checkpoints/char_lstm.pt")


if __name__ == "__main__":
    main()
