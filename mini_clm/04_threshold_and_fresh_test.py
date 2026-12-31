"""Step 4: the "I don't know" guard, with an honest estimate (Chapter 8 of the post).

Protocol:
  1. Sweep the threshold t on the 2,000 validation messages and the 30 DEV off-topic sentences.
  2. Choose t by a rule fixed in advance: the largest share of banking messages answered,
     while rejecting at least 90% of the DEV sentences.
  3. Only then score the 3,080 test messages and the 30 FRESH sentences, once.
The fresh set has 15 clearly off-topic sentences and 15 near-banking questions that the 77 intents
do not cover (taxes, loans, stocks...).

    python 04_threshold_and_fresh_test.py       # needs data/clm_mini.pt from step 1
"""
import math

import torch
import torch.nn.functional as F

from common import QwenEmbedder, auroc, get_device, load_banking77, load_vectors
from offtopic_sentences import DEV, FRESH_CLEAR, FRESH_NEAR
from common import make_head, DATA


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, (m - h) * 100), (m + h) * 100


if __name__ == "__main__":
    ckpt = torch.load(DATA / "clm_mini.pt", map_location="cpu")
    msg_head = make_head(); msg_head.load_state_dict(ckpt["msg_head"]); msg_head.eval()
    action = ckpt["action_vectors"]
    x, xt, _ = load_vectors()
    _, y, _, yt, names = load_banking77()
    va = ckpt["val_idx"]

    def top(vecs):
        with torch.no_grad():
            return (F.normalize(msg_head(vecs), dim=1) @ action.T).max(dim=1)

    embed = QwenEmbedder(get_device())
    texts_vec = lambda ss: torch.cat([embed(ss[i:i + 16]) for i in range(0, len(ss), 16)])

    val_cos, val_pred = top(x[va]); val_ok = (val_pred == y[va]).float()
    dev_cos, _ = top(texts_vec(DEV))
    print(f"AUROC, validation messages vs DEV sentences: {auroc(val_cos, dev_cos):.3f}\n")
    print("t     answered  correct|answered  DEV accepted")
    chosen = None
    for t in [round(0.30 + 0.05 * i, 2) for i in range(9)]:
        k = val_cos >= t
        rej = 1 - (dev_cos >= t).float().mean().item()
        print(f"{t:.2f}  {k.float().mean()*100:6.1f}%   {val_ok[k].mean()*100 if k.any() else 0:6.1f}%          {(1-rej)*100:5.1f}%")
        if chosen is None and rej >= 0.90:
            chosen = t                       # smallest t that rejects >= 90% = the largest coverage
    print(f"\nchosen t = {chosen}  (rule: largest coverage with >= 90% of DEV rejected)\n")

    # ---- the one-time test (nothing above looked at these) ----
    test_cos, test_pred = top(xt); test_ok = (test_pred == yt)
    k = test_cos >= chosen
    print(f"TEST, {len(yt)} banking messages: answered {k.float().mean()*100:.1f}%, correct when answered {test_ok[k].float().mean()*100:.1f}%, "
          f"wrong answers over all {((~test_ok) & k).float().mean()*100:.1f}% (no guard: {(~test_ok).float().mean()*100:.1f}%), "
          f"turned away {(~k).float().mean()*100:.1f}%")
    for name, sents in [("fresh clearly off-topic", FRESH_CLEAR), ("fresh near-banking", FRESH_NEAR), ("fresh all", FRESH_CLEAR + FRESH_NEAR)]:
        c, _ = top(texts_vec(sents)); acc = int((c >= chosen).sum()); lo, hi = wilson(acc, len(sents))
        print(f"{name:<24} accepted {acc} of {len(sents)} ({acc/len(sents)*100:.0f}%, 95% interval {lo:.0f} to {hi:.0f}%)   AUROC vs test {auroc(test_cos, c):.3f}")
