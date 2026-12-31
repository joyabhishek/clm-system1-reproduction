"""Step 5: route a message to the best action, with the guard, from a fresh session.

    python 05_route.py "I tried to top up my account but it failed."
    python 05_route.py --demo            # a few messages, then add a new option without retraining

Needs data/clm_mini.pt from step 1. route() is the function from Chapters 7 and 8 of the post.
"""
import sys

import torch
import torch.nn.functional as F

from common import DATA, QwenEmbedder, get_device, make_head

THRESHOLD = 0.60          # answer only if the best cosine is at least this (chosen in step 4)

device = get_device()
ckpt = torch.load(DATA / "clm_mini.pt", map_location="cpu")
embedder = QwenEmbedder(device)                                   # frozen Qwen3-0.6B, last-token pooling
msg_head, act_head = make_head(), make_head()
msg_head.load_state_dict(ckpt["msg_head"]); act_head.load_state_dict(ckpt["act_head"])
msg_head, act_head = msg_head.to(device).eval(), act_head.to(device).eval()
scale = ckpt["log_scale"].exp().item()
names = list(ckpt["names"])
action_vectors = ckpt["action_vectors"].to(device)               # cached once: one row per option


@torch.no_grad()
def route(message, k=3, threshold=THRESHOLD):
    m = F.normalize(msg_head(embedder([message]).to(device)), dim=1)       # [1, 256], length 1
    cos = (m @ action_vectors.T)[0]                                         # one cosine per option
    probs = F.softmax(scale * cos, dim=0)                                   # shares of 100%
    top_cos, top_ids = cos.topk(min(k, len(names)))
    top = [{"intent": names[i], "cosine": c.item(), "probability": probs[i].item()} for c, i in zip(top_cos, top_ids)]
    accepted = top[0]["cosine"] >= threshold                                # the guard reads the cosine, not the probability
    return {"message": message, "intent": top[0]["intent"] if accepted else "out_of_scope", "accepted": accepted, "top": top}


@torch.no_grad()
def add_option(name):
    """A new action is one new vector. No retraining (but see the post: a name unlike the 77 transfers weakly)."""
    global action_vectors
    vec = F.normalize(act_head(embedder([name]).to(device)), dim=1)
    action_vectors = torch.cat([action_vectors, vec]); names.append(name)


def show(r):
    print(f"{r['message']!r}  ->  {r['intent']}")
    for t in r["top"]:
        print(f"    {t['intent']:<36} cosine {t['cosine']:.3f}   probability {t['probability']:.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--demo":
        for m in ["I tried to top up my account but it failed.", "What is the weather today?", "How do I file my tax return?"]:
            show(route(m))
        msg = "Can I talk to a human?"
        print("\nadding the option 'contact_human_agent' (no retraining)")
        add_option("contact_human_agent")
        r = route(msg, k=len(names))
        rank = [t["intent"] for t in r["top"]].index("contact_human_agent") + 1
        print(f"{msg!r}: the new option ranks {rank} of {len(names)} (cosine {r['top'][rank-1]['cosine']:.2f})")
    else:
        show(route(" ".join(args) or "My card has not arrived yet"))
