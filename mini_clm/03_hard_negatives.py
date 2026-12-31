"""Step 3: do hard negatives help? (Figure 15 in the post)

Four ways to build each batch of 64, same loss and heads as step 1, 5 seeds:
    random      : a fresh random batch every step
    rand_group  : 8 groups x 4 random intents x 2 messages (a control for the grouped layout)
    hard        : 8 groups x (an intent + its 3 nearest neighbours) x 2 messages
    hard_mask   : like hard, but neighbours inside a group are masked out of each other's softmax
"Neighbours" are the closest intent vectors of a head trained with random batches (seed 99).
hard-20 / easy-20 are the 20 intents with the closest / most distant neighbour.

    python 03_hard_negatives.py       # about 15 minutes on a laptop CPU
"""
import math
import statistics as st

import torch
import torch.nn.functional as F

from common import accuracy, clm_loss, load_banking77, load_vectors, make_head, split_train_val, top1_scores, train_heads

K = 3


def run(variant, seed, x, y, xt, yt, label_x, nbr, hard, easy):
    import torch.nn as nn
    tr, va = split_train_val(len(x), seed)
    xtr, ytr = x[tr], y[tr]
    pools = [(ytr == c).nonzero().flatten() for c in range(77)]
    rng = torch.Generator().manual_seed(500 + seed)
    state = {}

    def grouped_batch():
        seeds = torch.randperm(77, generator=rng)[:8].tolist()
        idx, grp = [], []
        for gi, s in enumerate(seeds):
            members = [s] + (nbr[s][:K] if variant.startswith("hard") else torch.randperm(77, generator=rng)[:K].tolist())
            for c in members:
                idx += pools[c][torch.randint(len(pools[c]), (2,), generator=rng)].tolist(); grp += [gi] * 2
        state["grp"] = torch.tensor(grp)
        return torch.tensor(idx)

    if variant == "random":
        sampler = lambda: torch.randperm(len(xtr), generator=rng)[:64]
        mh, ah, _ = train_heads(xtr, ytr, label_x, seed, batch_sampler=sampler)
    elif variant != "hard_mask":
        mh, ah, _ = train_heads(xtr, ytr, label_x, seed, batch_sampler=grouped_batch)
    else:
        # same as "hard", with the neighbours of each group also masked: custom loop
        torch.manual_seed(seed)
        mh, ah = make_head(), make_head()
        ls = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        opt = torch.optim.AdamW(list(mh.parameters()) + list(ah.parameters()) + [ls], lr=1e-3)
        for _ in range(20 * math.ceil(len(xtr) / 64)):
            i = grouped_batch(); ids = ytr[i]; grp = state["grp"]
            zm, za = F.normalize(mh(xtr[i]), dim=1), F.normalize(ah(label_x[ids]), dim=1)
            lg = ls.exp() * (zm @ za.T)
            eye = torch.eye(len(ids), dtype=torch.bool)
            lg = lg.masked_fill((((ids[:, None] == ids[None, :]) | (grp[:, None] == grp[None, :])) & ~eye), float("-inf"))
            lab = torch.arange(len(ids))
            loss = (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); ls.data.clamp_(max=math.log(100))
    s = top1_scores(mh, ah, xt, label_x)
    sel = lambda cls: torch.isin(yt, cls)
    return dict(test=accuracy(s, yt), hard20=accuracy(s[sel(hard)], yt[sel(hard)]), easy20=accuracy(s[sel(easy)], yt[sel(easy)]))


if __name__ == "__main__":
    x, xt, label_x = load_vectors()
    _, y, _, yt, names = load_banking77()
    # neighbours from a reference head trained with random batches (seed 99)
    tr, _ = split_train_val(len(x), 99)
    _, ah, _ = train_heads(x[tr], y[tr], label_x, 99)
    with torch.no_grad():
        a = F.normalize(ah(label_x), dim=1); S = a @ a.T; S.fill_diagonal_(-2)
    nbr = {c: S[c].argsort(descending=True).tolist() for c in range(77)}
    top = S.max(1).values
    hard, easy = top.argsort(descending=True)[:20], top.argsort()[:20]
    import torch.nn as nn  # noqa: F811 (used inside run)
    for variant in ["random", "rand_group", "hard", "hard_mask"]:
        rs = [run(variant, s, x, y, xt, yt, label_x, nbr, hard, easy) for s in range(5)]
        print(variant, "  ".join(f"{k} {st.mean(r[k] for r in rs):.1f} +- {st.pstdev(r[k] for r in rs):.1f}" for k in rs[0]), flush=True)
