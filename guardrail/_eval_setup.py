"""Shared setup for steps 03 and 04: score the validation messages and the
off-topic sentences with the trained model.

It returns the numbers both scripts need, so they don't repeat the same code.
"""
import torch
import torch.nn.functional as F

from common import DATA_DIR, QwenEmbedder, cosines, get_device, load_banking77, load_heads
from off_topic_messages import OFF_TOPIC


@torch.no_grad()
def build():
    device = get_device()
    msg_head, act_head, log_scale, ckpt = load_heads(device)
    _, train_labels, _, _, names = load_banking77()

    # Re-create the exact validation / training split used in 02_train_clm.py
    train_x = torch.load(DATA_DIR / "train_embeddings.pt")
    label_x = torch.load(DATA_DIR / "label_embeddings.pt").to(device)
    val_x = train_x[ckpt["val_idx"]].to(device)
    val_labels = train_labels[ckpt["val_idx"]].to(device)
    fit_x = train_x[ckpt["fit_idx"]].to(device)

    off_x = QwenEmbedder(device)(OFF_TOPIC).to(device)       # raw Qwen vectors

    return dict(
        device=device, names=names, msg_head=msg_head, act_head=act_head,
        scale=log_scale.exp().item(),
        label_x=label_x, val_x=val_x, val_labels=val_labels, fit_x=fit_x, off_x=off_x,
        # cosines of every message against the 77 intents, AFTER the heads
        val_cos=cosines(msg_head(val_x), act_head(label_x)),
        off_cos=cosines(msg_head(off_x), act_head(label_x)),
    )
