# Guardrail: teaching a System 1 model to say "I don't know"

A model trained on 77 banking intents will happily pick one of them for *any*
message. Ask it about the weather and it can be 93% sure it's `card_delivery_estimate`.
This folder shows how to detect that and refuse.

## The scripts, in order

| script | what it does |
|---|---|
| `common.py` | helpers: the Qwen embedder, the projection head, cosine scores, AUROC |
| `01_embed_banking77.py` | runs frozen Qwen once and caches the vectors (~7 min, run once) |
| `02_train_clm.py` | trains the two heads with the in-batch contrastive loss, a learnable scale and duplicate masking |
| `03_auroc_scores.py` | compares six "how in-scope is this?" scores with AUROC |
| `04_threshold_sweep.py` | the answered / accuracy / off-topic trade-off for each threshold |
| `05_route_with_threshold.py` | the finished guard: route a message or return `out_of_scope` |
| `06_float32_trap.py` | why a softmax AUROC can look worse than it should |
| `off_topic_messages.py` | the 24 hand-written off-topic test sentences |

```bash
pip install -r ../requirements.txt
python 01_embed_banking77.py
python 02_train_clm.py
python 03_auroc_scores.py
python 04_threshold_sweep.py
python 05_route_with_threshold.py "I want to change my PIN"
```

Cached vectors and the trained heads are written to `data/` (git-ignored).

## What to expect

Training starts from random weights and the validation split is random, so **your numbers
will differ from the blog's**. Two runs of this code:

| | blog run | fresh re-run of these scripts |
|---|---|---|
| validation accuracy (77 intents) | ~77% | 77.6% (test: 77.2%) |
| learned logit scale | 32.26 | 31.32 |
| AUROC, top-1 cosine | **0.914** | **0.872** |
| AUROC, top-1 softmax probability | 0.795 | 0.706 |
| AUROC, banking vector, raw Qwen, cosine | 0.878 | 0.877 |
| AUROC, banking vector, after heads, cosine | 0.524 | 0.463 |
| at threshold 0.60: answered / accuracy / off-topic let through | 82% / 83.7% / 17% | 91% / 81.3% / 42% |

**What held up in both runs:** the top-1 cosine separates better than the softmax
probability, and the raw-Qwen banking vector works while the after-heads one is no better
than a coin flip.

**What did not:** the exact threshold. With only 24 off-topic sentences, one sentence moves
the "let through" rate by about 4 points, and the cosines shift a little with every
training run. So **re-run `04_threshold_sweep.py` on your own trained heads and pick your
own threshold**, ideally with a larger off-topic set. Do not copy 0.60.

## Limits (please read before reusing)

- Only **24** off-topic sentences, all written by one person, and the threshold was
  chosen while looking at them. Test on a fresh, larger set before trusting it.
  Include hard cases that sound like banking.
- One training run per setting, no seeds compared.
- A 0.6B model with last-token pooling. Other poolings or larger models may behave differently.
- A cosine threshold cannot separate every wrong answer from every right one:
  some in-scope messages score low and some wrong in-scope answers score high.

## Ideas to try

- A bigger, harder off-topic set.
- An explicit "other" class, tested on off-topic *types* it never saw in training.
- Compare mean pooling with last-token pooling.
- Hand off to a human instead of answering when the cosine is low.
