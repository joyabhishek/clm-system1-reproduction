"""Side experiment: why a softmax-based AUROC can look WORSE than it should.

In theory softmax never changes the order of scores, so AUROC should not change.
In practice, computers store numbers with limited precision. When a probability
is extremely close to 1, many different scores round to exactly 1.0, and tied
scores only earn half a point in AUROC.

Usage:  python 06_float32_trap.py     (needs no data, runs instantly)
"""
import torch

x = torch.tensor([0.60, 0.70, 0.80, 0.85, 0.90, 0.95])     # six DIFFERENT cosines

for scale in (20.0, 32.26):
    logits = torch.stack([scale * x, torch.zeros_like(x)], dim=1)
    p = torch.softmax(logits, dim=1)[:, 0]
    print(f"scale {scale:5.2f}: {p.tolist()}")
    print(f"           distinct values: {p.unique().numel()} of {len(x)}")
