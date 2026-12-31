"""Shared helpers for the mini_clm scripts.

Reuses guardrail/common.py (device, the frozen Qwen embedder, the head, AUROC,
BANKING77 loader) and the Qwen vectors that guardrail/01_embed_banking77.py cached.
Build those once first (about 7 minutes on a laptop):

    python ../guardrail/01_embed_banking77.py
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
DATA = HERE / "data"                       # git-ignored: re-created by the scripts
DATA.mkdir(exist_ok=True)
GUARDRAIL_DATA = HERE.parent / "guardrail" / "data"

# Load guardrail/common.py under another name (both folders have a common.py).
_spec = importlib.util.spec_from_file_location("guardrail_common", HERE.parent / "guardrail" / "common.py")
_g = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_g)
get_device, QwenEmbedder, make_head = _g.get_device, _g.QwenEmbedder, _g.make_head
auroc, load_banking77, QWEN_NAME = _g.auroc, _g.load_banking77, _g.QWEN_NAME


def load_vectors():
    """Cached Qwen vectors: train [10003, 1024], test [3080, 1024], and the 77 intent names [77, 1024].

    The message vectors come from guardrail/. The intent-name vectors are embedded ONE AT A TIME
    here (77 short runs, about a minute) and cached, so that adding a new option later uses
    exactly the same procedure as the original 77.
    """
    missing = [p for p in (GUARDRAIL_DATA / "train_embeddings.pt", GUARDRAIL_DATA / "test_embeddings.pt") if not p.exists()]
    if missing:
        raise SystemExit("Missing cached vectors. Create them once with:  python ../guardrail/01_embed_banking77.py")
    train = torch.load(GUARDRAIL_DATA / "train_embeddings.pt", map_location="cpu").float()
    test = torch.load(GUARDRAIL_DATA / "test_embeddings.pt", map_location="cpu").float()
    path = DATA / "label_embeddings.pt"
    if not path.exists():
        names = load_banking77()[4]
        embedder = QwenEmbedder(get_device())
        torch.save(torch.cat([embedder([n]) for n in names]), path)
    return train, test, torch.load(path, map_location="cpu").float()


def split_train_val(n, seed):
    """2,000 messages held out for validation, the rest for training. The seed changes the split."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(1000 + seed))
    return perm[2000:], perm[:2000]      # train indices, validation indices


def clm_loss(msg_head, act_head, msg_x, act_x, ids, log_scale, mask_twins=True, both_directions=True):
    """The in-batch contrastive loss from Chapter 6 of the blog post.

    Row i is message i, column j is the intent of message j. The right answer is the diagonal.
    Columns that hold the SAME intent as row i are set to -inf, so they are neither rewarded
    nor punished (mask_twins). The same is done down the columns (both_directions).
    """
    zm = F.normalize(msg_head(msg_x), dim=1)
    za = F.normalize(act_head(act_x), dim=1)
    logits = log_scale.exp() * (zm @ za.T)
    if mask_twins:
        twins = (ids[:, None] == ids[None, :]) & ~torch.eye(len(ids), dtype=torch.bool)
        logits = logits.masked_fill(twins, float("-inf"))
    labels = torch.arange(len(ids))
    loss = F.cross_entropy(logits, labels)
    if both_directions:
        loss = (loss + F.cross_entropy(logits.T, labels)) / 2
    return loss


def train_heads(x, y, label_x, seed, epochs=20, mask_twins=True, both_directions=True, batch_sampler=None):
    """Train two heads from scratch. Returns (msg_head, act_head, log_scale).

    batch_sampler(step_rng) -> tensor of row indices; the default is a fresh random batch of 64 per step.
    """
    import math
    import torch.nn as nn

    torch.manual_seed(seed)
    msg_head, act_head = make_head(), make_head()
    log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
    opt = torch.optim.AdamW(list(msg_head.parameters()) + list(act_head.parameters()) + [log_scale], lr=1e-3)
    steps = math.ceil(len(x) / 64)
    for _ in range(epochs):
        perm = torch.randperm(len(x))
        for s in range(steps):
            i = perm[s * 64:(s + 1) * 64] if batch_sampler is None else batch_sampler()
            loss = clm_loss(msg_head, act_head, x[i], label_x[y[i]], y[i], log_scale, mask_twins, both_directions)
            opt.zero_grad(); loss.backward(); opt.step()
            log_scale.data.clamp_(max=math.log(100))      # the ceiling used by CLIP
    return msg_head, act_head, log_scale


@torch.no_grad()
def top1_scores(msg_head, act_head, x, label_x):
    """Cosine of every message against every intent: [n, 77]."""
    return F.normalize(msg_head(x), dim=1) @ F.normalize(act_head(label_x), dim=1).T


def accuracy(scores, labels, k=1):
    return (scores.topk(k, dim=1).indices == labels[:, None]).any(dim=1).float().mean().item() * 100
