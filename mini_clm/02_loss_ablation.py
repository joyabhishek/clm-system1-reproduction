"""Step 2: what does each part of the loss buy? (Figure 13 in the post)

Same heads, same data, same 20 epochs, 5 seeds each, changing one thing at a time:
    plain : rows only, no mask
    mask  : rows only, twin columns masked with -inf
    full  : masked, rows + columns
Prints train / validation / test top-1, mean +- standard deviation over the seeds.

    python 02_loss_ablation.py        # about 5-10 minutes on a laptop CPU
"""
import statistics as st

from common import accuracy, load_banking77, load_vectors, split_train_val, top1_scores, train_heads

VARIANTS = {"plain": dict(mask_twins=False, both_directions=False),
            "mask": dict(mask_twins=True, both_directions=False),
            "full": dict(mask_twins=True, both_directions=True)}

if __name__ == "__main__":
    x, xt, label_x = load_vectors()
    _, y, _, yt, _ = load_banking77()
    for name, kw in VARIANTS.items():
        runs = []
        for seed in range(5):
            tr, va = split_train_val(len(x), seed)
            mh, ah, _ = train_heads(x[tr], y[tr], label_x, seed, **kw)
            runs.append({k: accuracy(top1_scores(mh, ah, xs, label_x), ys)
                         for k, xs, ys in [("train", x[tr], y[tr]), ("val", x[va], y[va]), ("test", xt, yt)]})
            print(f"  {name} seed {seed}: " + "  ".join(f"{k} {v:.1f}" for k, v in runs[-1].items()), flush=True)
        print(name, "  ".join(f"{k} {st.mean(r[k] for r in runs):.1f} +- {st.pstdev(r[k] for r in runs):.1f}" for k in runs[0]))
