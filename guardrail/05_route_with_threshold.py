"""Step 5: the finished guard. Route a message, or say "I don't know".

    1. embed the message with frozen Qwen
    2. pass it through the message head, normalize
    3. cosine against the 77 CACHED intent vectors (computed once with the action head)
    4. take the best one; if its cosine is below the threshold -> "out_of_scope"

Usage:
    python 05_route_with_threshold.py                      # runs the demo messages
    python 05_route_with_threshold.py "my card never came" # your own message
"""
import sys

import torch
import torch.nn.functional as F

from common import DATA_DIR, QwenEmbedder, get_device, load_banking77, load_heads

COSINE_THRESHOLD = 0.60     # chosen in step 4; tune it for your own use case


class Router:
    def __init__(self, threshold=COSINE_THRESHOLD):
        self.device = get_device()
        self.threshold = threshold
        self.embed = QwenEmbedder(self.device)
        self.msg_head, act_head, _, _ = load_heads(self.device)
        self.names = load_banking77()[-1]

        # The intent vectors only change if you retrain or add an intent, so they
        # are computed ONCE and cached. Adding intent #78 = embed its name, push it
        # through act_head, append one row. No retraining needed.
        with torch.no_grad():
            label_x = torch.load(DATA_DIR / "label_embeddings.pt").to(self.device)
            self.action_vectors = F.normalize(act_head(label_x), dim=1)

    @torch.no_grad()
    def __call__(self, message):
        vec = F.normalize(self.msg_head(self.embed(message).to(self.device)), dim=1)
        cos = (vec @ self.action_vectors.T)[0]
        top_cos, top_id = cos.max(dim=0)
        best = self.names[top_id.item()]
        accepted = top_cos.item() >= self.threshold
        return {"message": message,
                "intent": best if accepted else "out_of_scope",
                "best_intent": best,
                "top1_cosine": round(top_cos.item(), 4),
                "accepted": accepted}


if __name__ == "__main__":
    router = Router()
    messages = sys.argv[1:] or [
        "What is the weather today ?",
        "How do you determine your exchange rates?",
        "I tried recharging my account but it failed.",
        "Will it rain in London tomorrow?",
    ]
    for m in messages:
        print(router(m))
