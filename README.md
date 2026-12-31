# CLM System 1 reproduction

Learning how a **System 1 model** works by rebuilding a small one from scratch,
one experiment at a time. It is inspired by the
[Contrastive Language Model (CLM)](https://github.com/Contrastive-LM/CLM) project.

A System 1 model doesn't write text. You give it a **situation** (a message) and a
list of **candidate actions** (for example intents or tools), and it **scores every
action**. A frozen language model turns text into vectors, two small trainable
"heads" reshape them, and a cosine similarity says how well a message matches an action.

Everything runs on a laptop (tested on an 8 GB Apple-silicon Mac) with the small
`Qwen/Qwen3-0.6B` model.

## Projects

| folder | what it builds | blog post |
|---|---|---|
| [`guardrail/`](guardrail/) | Train the model on BANKING77, then teach it to say **"I don't know"** to off-topic messages | *My banking bot was 93% sure about the weather* |
| [`logit_scale/`](logit_scale/) | The one number before the softmax: why a cosine needs a **scale**, and how to set it (constant, learned, learned as log s, with a ceiling) | *The number before the softmax decided whether my model learned* |
| [`mini_clm/`](mini_clm/) | The whole thing in one place: the loss with duplicate masking, hard negatives, `route(message, k)`, adding an option without retraining, and the "I don't know" guard. 79.4% top-1 on 77 intents | *Can a tiny model pick the answer instead of writing it?* |

## Quick start

```bash
git clone <this repo>
cd clm-system1-reproduction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd guardrail
python 01_embed_banking77.py        # ~7 min on a laptop, run once
python 02_train_clm.py
python 03_auroc_scores.py
```

See [`guardrail/README.md`](guardrail/README.md) for what each step does.

The `logit_scale/` experiments reuse the vectors cached by `guardrail/01_embed_banking77.py`, so run that
step first, then:

```bash
cd logit_scale
python run_experiments.py all       # ~20-30 min on a laptop CPU, or run one: sweep | learn | clamp | small | ceiling
python summarize.py
```

See [`logit_scale/README.md`](logit_scale/README.md) for the details.

`mini_clm/` also reuses those cached vectors; see [`mini_clm/README.md`](mini_clm/README.md).
