"""The logit-scale experiments from the blog post.

    python run_experiments.py sweep      # 10 fixed scales x 3 seeds      (30 runs)
    python run_experiments.py learn      # learn s directly vs as log s   (12 runs)
    python run_experiments.py clamp      # a long run, with and without the clamp at 100
    python run_experiments.py small      # 1,000 messages, 300 epochs: the loss reaches 0
    python run_experiments.py ceiling    # ceiling of 20 vs 100 vs none   (18 runs)
    python run_experiments.py all

Every run trains the same model from scratch: two heads 1024 -> 512 -> 256 (ReLU), cosine
scores, the in-batch contrastive loss in both directions with duplicate-intent masking,
AdamW lr 1e-3, batch 64. 2,000 training messages are held out as validation. The only thing
that changes between runs is HOW THE SCALE s IS SET. Results go to results/res_<name>.json.
"""
import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RESULTS, load_data, make_head, set_threads

set_threads()
D = load_data()
tr, te, lab, ytr, yte = D["tr"], D["te"], D["lab"], D["ytr"], D["yte"]

# A fixed random 2,000-message validation split, carved out of the training set.
perm = torch.randperm(len(tr), generator=torch.Generator().manual_seed(1234))
val_idx, fit_idx = perm[:2000], perm[2000:]
Xf, yf = tr[fit_idx], ytr[fit_idx]      # what we train on (8,003 messages)
Xv, yv = tr[val_idx], ytr[val_idx]      # validation (2,000)

CLIP_INIT = 1 / 0.07                     # CLIP's starting scale, about 14.3


def run(name, mode, init, epochs=20, seed=0, clamp=None, scale_lr=None,
        log_every_step=False, X=None, y=None):
    """Train once. `mode` says how the scale s is set:

        'fixed'   s = init, never changes
        'direct'  s is a parameter, stored as s itself
        'log'     the parameter is theta = log s, and the model uses s = e^theta

    `init` is the starting scale s (not its log). `clamp` is a ceiling on s.
    """
    X = Xf if X is None else X
    y = yf if y is None else y
    torch.manual_seed(seed)
    msg_head, act_head = make_head(), make_head()
    groups = [{"params": list(msg_head.parameters()) + list(act_head.parameters())}]
    p = None
    if mode != "fixed":
        p = nn.Parameter(torch.tensor(math.log(init) if mode == "log" else float(init)))
        groups.append({"params": [p], **({"lr": scale_lr} if scale_lr else {})})
    opt = torch.optim.AdamW(groups, lr=1e-3)

    def scale():
        if mode == "fixed":
            return torch.tensor(float(init))
        return p.exp() if mode == "log" else p

    hist = dict(name=name, mode=mode, init=init, clamp=clamp, scale_lr=scale_lr, seed=seed,
                epoch=[], train_loss=[], val_acc=[], scale=[], dead_rows=[], top5_share=[],
                step_scale=[], step_loss=[], nan=False, secs=0.0)
    t0 = time.time()
    order_gen = torch.Generator().manual_seed(seed + 99)
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=order_gen)
        tot, n, dead, rows, share_sum, share_n = 0.0, 0, 0, 0, 0.0, 0
        for st in range(0, len(order), 64):
            idx = order[st:st + 64]
            if len(idx) < 8:        # skip the tiny tail batch
                continue
            ids = y[idx]
            zm = F.normalize(msg_head(X[idx]), dim=1)           # [B, 256]
            za = F.normalize(act_head(lab[ids]), dim=1)         # [B, 256] the intent NAME of each pair
            logits = scale() * (zm @ za.T)                       # [B, B]
            same = ids[:, None] == ids[None, :]                  # two pairs with the same intent...
            logits = logits.masked_fill(same & ~torch.eye(len(ids), dtype=torch.bool), float("-inf"))
            target = torch.arange(len(ids))
            per_row = F.cross_entropy(logits, target, reduction="none")
            loss = (per_row.mean() + F.cross_entropy(logits.T, target)) / 2
            if not torch.isfinite(loss):
                hist["nan"] = True
                break
            with torch.no_grad():
                dead += (per_row < 1e-3).sum().item()            # rows that no longer teach anything
                rows += len(ids)
                # how much of the push-away lands on the 5 strongest wrong columns?
                pr = logits.softmax(1).masked_fill(torch.eye(len(ids), dtype=torch.bool), 0)
                neg = pr.sum(1, keepdim=True).clamp_min(1e-30)
                share_sum += (pr.topk(5, dim=1).values.sum(1, keepdim=True) / neg).mean().item()
                share_n += 1
            opt.zero_grad()
            loss.backward()
            opt.step()
            if clamp is not None and p is not None:              # the ceiling on s
                with torch.no_grad():
                    p.clamp_(max=math.log(clamp) if mode == "log" else clamp)
            tot += loss.item() * len(idx)
            n += len(idx)
            if log_every_step:
                hist["step_scale"].append(float(scale().item()))
                hist["step_loss"].append(loss.item())
        if hist["nan"]:
            break
        with torch.no_grad():                                     # validation: all 77 intents as candidates
            pred = (F.normalize(msg_head(Xv), dim=1) @ F.normalize(act_head(lab), dim=1).T).argmax(1)
            acc = (pred == yv).float().mean().item()
        hist["epoch"].append(ep + 1)
        hist["train_loss"].append(tot / max(n, 1))
        hist["val_acc"].append(acc)
        hist["scale"].append(float(scale().item()))
        hist["dead_rows"].append(dead / max(rows, 1))
        hist["top5_share"].append(share_sum / max(share_n, 1))
    hist["secs"] = time.time() - t0
    with torch.no_grad():
        pred = (F.normalize(msg_head(te), dim=1) @ F.normalize(act_head(lab), dim=1).T).argmax(1)
        hist["test_acc"] = (pred == yte).float().mean().item()
    last = lambda k: hist[k][-1] if hist[k] else float("nan")
    print(f"{name:34s} seed{seed} val={last('val_acc'):.4f} test={hist['test_acc']:.4f} "
          f"s_end={last('scale'):.2f} loss_end={last('train_loss'):.4f} nan={hist['nan']} {hist['secs']:.1f}s", flush=True)
    return hist


def sweep():        # fixed scales, 3 seeds each
    return [run(f"fixed {s}", "fixed", s, seed=seed)
            for s in [1, 3, 5, 10, 14.29, 20, 30, 50, 100, 300] for seed in range(3)]


def learn():        # direct vs log, from the CLIP starting value and from 1
    out = []
    for seed in range(3):
        step = seed == 0
        out.append(run("direct from 14.3", "direct", CLIP_INIT, seed=seed, log_every_step=step))
        out.append(run("log from 14.3, clamp 100", "log", CLIP_INIT, seed=seed, clamp=100, log_every_step=step))
        out.append(run("direct from 1", "direct", 1.0, seed=seed, log_every_step=step))
        out.append(run("log from 1, clamp 100", "log", 1.0, seed=seed, clamp=100, log_every_step=step))
    return out


def clamp():        # a faster-learning scale, a long run: with and without the clamp at 100
    return [run(f"log, scale lr 3e-2, clamp {c}", "log", CLIP_INIT, epochs=60, seed=seed, clamp=c,
                scale_lr=3e-2, log_every_step=seed == 0)
            for seed in range(3) for c in [None, 100]]


def small():        # the memorization regime: 1,000 messages, 300 epochs
    sub = torch.randperm(len(Xf), generator=torch.Generator().manual_seed(7))[:1000]
    return [run(f"1k msgs, clamp {c}", "log", CLIP_INIT, epochs=300, seed=seed, clamp=c, scale_lr=3e-2,
                log_every_step=seed == 0, X=Xf[sub], y=yf[sub])
            for seed in range(3) for c in [None, 100]]


def ceiling():      # where to put the ceiling: none, 100 (CLIP) or 20
    return [run(f"log, scale lr {lr}, clamp {c}", "log", CLIP_INIT, seed=seed, clamp=c, scale_lr=lr,
                log_every_step=seed == 0)
            for seed in range(3) for lr in [3e-2, 3e-1] for c in [None, 100, 20]]


EXPERIMENTS = dict(sweep=sweep, learn=learn, clamp=clamp, small=small, ceiling=ceiling)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    names = list(EXPERIMENTS) if which == "all" else [which]
    if any(n not in EXPERIMENTS for n in names):
        raise SystemExit(__doc__)
    for n in names:
        json.dump(EXPERIMENTS[n](), open(RESULTS / f"res_{n}.json", "w"))
        print(f"wrote results/res_{n}.json")
