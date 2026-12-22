"""Shared helpers for the logit-scale experiments.

The experiments train two small projection heads on top of *cached* Qwen vectors,
so they run in seconds. The vectors are made once by the guardrail project:

    python ../guardrail/01_embed_banking77.py        # ~7 minutes, run once
"""
import os
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

# Cached vectors written by guardrail/01_embed_banking77.py (git-ignored, re-created by that script).
EMB_DIR = HERE.parent / "guardrail" / "data"

QWEN_DIM = 1024     # size of one Qwen vector
HEAD_DIM = 256      # size of one vector coming out of a head


def set_threads(n=6):
    """The blog's numbers were produced on CPU with 6 threads."""
    torch.set_num_threads(min(n, os.cpu_count() or 1))


def load_data():
    """Cached Qwen vectors and BANKING77 labels, as plain float32 tensors."""
    files = {k: EMB_DIR / f"{k}_embeddings.pt" for k in ("train", "test", "label")}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit("Missing cached vectors:\n  " + "\n  ".join(missing) +
                         "\nCreate them once with:  python ../guardrail/01_embed_banking77.py")
    from datasets import load_dataset

    ds = load_dataset("PolyAI/banking77")
    return dict(
        tr=torch.load(files["train"], map_location="cpu").float(),    # [10003, 1024] one vector per message
        te=torch.load(files["test"], map_location="cpu").float(),     # [3080, 1024]
        lab=torch.load(files["label"], map_location="cpu").float(),   # [77, 1024]    one vector per intent NAME
        ytr=torch.tensor(ds["train"]["label"]),
        yte=torch.tensor(ds["test"]["label"]),
        names=ds["train"].features["label"].names,
    )


def make_head():
    """1024 -> 512 -> 256. The ReLU is essential: two Linear layers in a row collapse into one."""
    return nn.Sequential(nn.Linear(QWEN_DIM, 512), nn.ReLU(), nn.Linear(512, HEAD_DIM))
