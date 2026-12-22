"""Step 4: turn the top-1 cosine into a rule: answer only if cosine >= t.

For each threshold t we print three things, because they pull against each other:

    answered       share of real banking messages we still answer
    accuracy       how often those answers are right
    off-topic let  share of off-topic sentences we wrongly answer anyway
    through

A higher t is safer but answers fewer real questions. Pick t from what a wrong
answer costs you versus a wrong "I don't know". And remember: only 24 off-topic
sentences were used, so test your final t on a fresh set.

Usage:  python 04_threshold_sweep.py
"""
from _eval_setup import build

THRESHOLDS = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]


def main():
    s = build()
    pos_cos, pred = s["val_cos"].max(dim=1)
    neg_cos = s["off_cos"].max(dim=1).values
    correct = pred == s["val_labels"]

    print(f"{'t':>5} | answered | accuracy when answered | off-topic let through | "
          f"per 100 real messages: wrong / don't know")
    for t in THRESHOLDS:
        kept = pos_cos >= t
        answered = kept.float().mean().item()
        acc = correct[kept].float().mean().item() if kept.any() else float("nan")
        off = (neg_cos >= t).float().mean().item()
        wrong = round(100 * answered * (1 - acc))
        print(f"{t:5.2f} | {answered:7.0%} | {acc:22.1%} | {off:21.0%} | "
              f"{wrong:3d} / {round(100 * (1 - answered)):3d}")


if __name__ == "__main__":
    main()
