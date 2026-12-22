# logit_scale: the number before the softmax

Code behind the blog post *The number before the softmax decided whether my model learned*.

The model is a small bi-encoder (a CLM-style "System 1" model). A frozen Qwen3-0.6B embeds the message and each candidate intent. Two small heads (1024→512→256) project them. After L2 normalization, `cosine × s` goes into a softmax and cross-entropy over the other intents in the batch. The experiments are all about that `s`: a constant, a learned value, a log-parameterized value, and a ceiling on it.

Task: BANKING77 (77 intents; 10,003 train, 3,080 test; 2,000 train rows held out for validation).

## Setup

This folder reuses the cached Qwen embeddings from `../guardrail/`. Build them first (about 10–15 minutes on a laptop, once):

```bash
pip install -r ../requirements.txt
cd ../guardrail && python 01_embed_banking77.py && cd ../logit_scale
```

## Run

```bash
python run_experiments.py all        # everything below, about 20–30 min
python run_experiments.py sweep      # or one experiment at a time
python summarize.py                  # averages over seeds -> results/summary.json + a printed table
```

Run these directly (not with `python -I`) so the sibling `common.py` is importable.

| Experiment | What it runs | Blog chapter |
|---|---|---|
| `sweep` | fixed s ∈ {1, 3, 5, 10, 14.29, 20, 30, 50, 100, 300}, 3 seeds each (30 runs) | constant sweep |
| `learn` | s stored directly vs stored as log s, from s = 1 and from s = 14.3 | learn it / log trick |
| `clamp` | 60 epochs, clamp at 100 vs no clamp | false victory |
| `small` | 1,000 messages, 300 epochs | small-data check |
| `ceiling` | ceiling of 20 on s | ceiling |

Each run writes `results/res_<name>.json` (per-epoch loss, validation and test accuracy, and the scale). The `results/` folder in this repo holds one complete re-run so you can compare without running anything.

## Your numbers will differ a little

The trends reproduce. The exact numbers do not, and you should not expect them to. Same-seed repeats on one machine are bit-identical, but changing the thread count, CPU or torch version changes the order of floating-point sums, and 20 epochs of training amplify that into a difference of a point or two in accuracy. I saw this directly: the same config (s = 10, seed 0) gave 83.2% test accuracy with 6 threads and 82.5% with 1 thread.

Blog run vs. a fresh re-run (3-seed mean test accuracy):

| Config | Blog | Fresh re-run |
|---|---|---|
| fixed s = 1 | 51.0% | 48.9% |
| fixed s = 10 (the peak) | 82.8% | 82.7% |
| fixed s = 100 | 74.0% | 77.0% |
| s stored directly, start 1 (ends ≈ 3.4) | 63.5% | 62.0% |
| log s, start 1 (ends ≈ 10) | 77.2% | 78.1% |
| log s, start 14.3, clamp 100 (ends ≈ 32) | 78.1% | 79.1% |
| ceiling 20 (scale stays at 20.0) | 81.1% | 80.4% |

What should hold on your machine: the peak sits near s ≈ 10 at about 82–83%; s = 1 stays around 50%; a directly stored scale barely moves (1 → ~3.4 in 2,500 steps); the log version reaches ~10 from 1; starting at 14.3 the log version climbs to ~32 while accuracy goes down, and a ceiling of 20 fixes that. Single-config gaps of one to three points are noise from the effects above, not a different result.

## Limits

- Three seeds per config is enough to see the trends and not enough for tight error bars.
- One dataset and one frozen encoder. The best fixed `s` depends on batch size, data and encoder; that is the point of the post.
