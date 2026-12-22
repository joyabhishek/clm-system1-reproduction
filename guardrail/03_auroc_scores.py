"""Step 3: which score best separates banking messages from off-topic ones?

We try six scores and grade each with AUROC (see common.auroc).

    1. Top-1 cosine                      best of the 77 intents, how similar
    2. Banking vector, raw Qwen, cosine  similarity to ONE averaged "banking" arrow
    3. Top-1 softmax probability         the winner's share of 100%
    4. Banking vector, raw Qwen, softmax cosine squashed into a 0-1 probability (scale 20)
    5. Banking vector, after heads, cosine
    6. Banking vector, after heads, softmax (squashed with the learned scale)

Usage:  python 03_auroc_scores.py
"""
import torch
import torch.nn.functional as F

from _eval_setup import build
from common import auroc


def squash(cos, scale):
    """Turn a cosine into a 0-1 'probability' by a softmax against a zero baseline."""
    logits = torch.stack([scale * cos, torch.zeros_like(cos)], dim=1)
    return F.softmax(logits, dim=1)[:, 0]


@torch.no_grad()
def main():
    s = build()
    scale = s["scale"]

    # --- scores 1 and 3: use the best of the 77 intents -------------------
    pos_cos, neg_cos = s["val_cos"].max(dim=1).values, s["off_cos"].max(dim=1).values
    pos_prob = F.softmax(scale * s["val_cos"], dim=1).max(dim=1).values
    neg_prob = F.softmax(scale * s["off_cos"], dim=1).max(dim=1).values

    # --- the "banking vector": the average of all training message vectors --
    raw_bank = F.normalize(F.normalize(s["fit_x"], dim=1).mean(0), dim=0)
    post_bank = F.normalize(F.normalize(s["msg_head"](s["fit_x"]), dim=1).mean(0), dim=0)

    raw_pos = F.normalize(s["val_x"], dim=1) @ raw_bank
    raw_neg = F.normalize(s["off_x"], dim=1) @ raw_bank
    post_pos = F.normalize(s["msg_head"](s["val_x"]), dim=1) @ post_bank
    post_neg = F.normalize(s["msg_head"](s["off_x"]), dim=1) @ post_bank

    rows = [
        ("1. Top-1 cosine", auroc(pos_cos, neg_cos)),
        ("2. Banking vector, raw Qwen, cosine", auroc(raw_pos, raw_neg)),
        ("3. Top-1 softmax probability", auroc(pos_prob, neg_prob)),
        ("4. Banking vector, raw Qwen, softmax", auroc(squash(raw_pos, 20.0), squash(raw_neg, 20.0))),
        ("5. Banking vector, after heads, cosine", auroc(post_pos, post_neg)),
        ("6. Banking vector, after heads, softmax", auroc(squash(post_pos, scale), squash(post_neg, scale))),
    ]
    print(f"learned logit scale = {scale:.2f}\n")
    for name, value in rows:
        print(f"{name:45s} AUROC {value:.4f}")

    # --- the three piles of top-1 cosines (the numbers behind the box plot) --
    import pandas as pd  # optional, only for the pretty summary
    right = s["val_cos"].argmax(1) == s["val_labels"]
    print("\nTop-1 cosine, summary of the three piles")
    print(pd.DataFrame({
        "off-topic": pd.Series(neg_cos.cpu()).describe(),
        "in scope, right": pd.Series(pos_cos[right].cpu()).describe(),
        "in scope, wrong": pd.Series(pos_cos[~right].cpu()).describe(),
    }).round(3))


if __name__ == "__main__":
    main()
