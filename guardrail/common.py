"""Shared helpers for the guardrail scripts.

Everything the numbered scripts have in common lives here, so each script can
stay short and focus on one idea:

    - which device to use (Apple GPU "mps", NVIDIA "cuda", or plain "cpu")
    - how to turn text into ONE vector with the frozen Qwen model
    - the two trainable "projection heads"
    - the cosine-similarity score, and the AUROC metric
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Folder where the cached embeddings and the trained heads are stored.
# These files are big and are re-created by the scripts, so git ignores them.
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

QWEN_NAME = "Qwen/Qwen3-0.6B"   # small enough for an 8 GB laptop
QWEN_DIM = 1024                 # size of one Qwen vector
HEAD_DIM = 256                  # size of one vector coming out of a head


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------
# 1. Text -> one vector, using the FROZEN Qwen model
# --------------------------------------------------------------------------
class QwenEmbedder:
    """Turns a list of strings into a [n, 1024] tensor.

    Qwen reads left to right, so the vector of the LAST token has "seen" the
    whole sentence. We keep only that vector as the summary of the text.
    """

    def __init__(self, device):
        from transformers import AutoModel, AutoTokenizer  # imported here: slow

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(QWEN_NAME)
        self.model = AutoModel.from_pretrained(QWEN_NAME).to(device).eval()

    @torch.no_grad()
    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        # padding=True makes all texts in the batch the same length by adding
        # filler tokens. The attention_mask marks real tokens with 1, padding with 0.
        inputs = self.tok(texts, padding=True, return_tensors="pt").to(self.device)
        hidden = self.model(**inputs).last_hidden_state          # [batch, tokens, 1024]

        # Padding may sit on the right, so "the last token" is NOT always the
        # final column. The number of real tokens minus 1 is its position.
        last = inputs["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(len(texts), device=self.device)
        return hidden[rows, last].float().cpu()                   # [batch, 1024]


# --------------------------------------------------------------------------
# 2. The trainable part: two small projection heads
# --------------------------------------------------------------------------
def make_head():
    """1024 -> 512 -> 256. The ReLU in the middle is essential: without it,
    two Linear layers in a row collapse into a single Linear layer."""
    return nn.Sequential(
        nn.Linear(QWEN_DIM, 512),
        nn.ReLU(inplace=True),
        nn.Linear(512, HEAD_DIM),
    )


def load_heads(device, path=None):
    """Load the trained heads and the learned logit scale saved by 02_train_clm.py."""
    ckpt = torch.load(path or DATA_DIR / "clm_heads.pt", map_location="cpu")
    msg_head, act_head = make_head(), make_head()
    msg_head.load_state_dict(ckpt["msg_head"])
    act_head.load_state_dict(ckpt["act_head"])
    msg_head.to(device).eval()
    act_head.to(device).eval()
    return msg_head, act_head, ckpt["logit_scale"], ckpt


# --------------------------------------------------------------------------
# 3. Scores and metrics
# --------------------------------------------------------------------------
def cosines(msg_vectors, act_vectors):
    """Cosine similarity of every message with every action: [n_msgs, n_actions].

    Normalizing to length 1 first means a plain dot product IS the cosine.
    """
    return F.normalize(msg_vectors, dim=1) @ F.normalize(act_vectors, dim=1).T


def auroc(pos, neg):
    """The "card game": draw one in-scope score and one off-topic score at random;
    how often is the in-scope one higher? Ties count as half a win.

        1.0 = always higher (perfect)   0.5 = coin flip (useless)
    """
    pos, neg = pos.float().cpu(), neg.float().cpu()
    diff = pos[:, None] - neg[None, :]            # every in-scope vs every off-topic
    return (diff > 0).float().mean().item() + 0.5 * (diff == 0).float().mean().item()


def load_banking77():
    """Returns (train_texts, train_labels, test_texts, test_labels, intent_names)."""
    from datasets import load_dataset

    ds = load_dataset("PolyAI/banking77")
    names = ds["train"].features["label"].names
    return (ds["train"]["text"], torch.tensor(ds["train"]["label"]),
            ds["test"]["text"], torch.tensor(ds["test"]["label"]), names)
