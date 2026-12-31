# mini_clm: a small contrastive language model, end to end

The full build behind the blog post *Can a tiny model pick the answer instead of writing it?*
A frozen Qwen3-0.6B plus two small heads picks one of 77 banking intents, can take a new
option without retraining, and says "I don't know" to off-topic messages.

Run `../guardrail/01_embed_banking77.py` once first. These scripts reuse the vectors it caches
in `../guardrail/data/`.

| script | what it does | post chapter |
|---|---|---|
| `common.py` | the loss (mask, both directions), the training loop, the validation split, top-k accuracy | 4-6 |
| `01_train_and_save.py` | trains both heads (seed 2) and saves `data/clm_mini.pt`. Expect validation 79.05, test 79.38, scale 31.91 | 6 |
| `02_loss_ablation.py` | plain vs mask vs full loss, five seeds | 6 |
| `03_hard_negatives.py` | random vs hard batches, with and without the mask | 7 |
| `04_threshold_and_fresh_test.py` | threshold table, the pre-fixed rule (t = 0.60), the one-time test on fresh sentences | 8 |
| `05_route.py` | `route(message, k)`, `add_option(name)`, a CLI and `--demo` | 7-8 |
| `offtopic_sentences.py` | 30 dev and 30 fresh off-topic sentences | 8 |

```bash
cd mini_clm
python 01_train_and_save.py
python 04_threshold_and_fresh_test.py
python 05_route.py "my card has not arrived"
python 05_route.py --demo
```

Numbers move a little between runs because training starts from random weights.
