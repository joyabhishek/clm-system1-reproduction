"""Step 2: train the two projection heads with the CLM loss.

The pipeline for one batch of 64 (message, intent) pairs:

    message vector --msg_head--> normalize --\
                                              >-- cosines [64, 64] x scale -> cross-entropy
    intent  vector --act_head--> normalize --/

Row i of the table is message i against the 64 intents in the batch. The right
answer for row i is column i (the diagonal). Every other column is a free
wrong answer. That is the "contrast" in contrastive learning.

Usage:  python 02_train_clm.py            (about a minute on a laptop)
Saves:  data/clm_heads.pt  (the heads, the learned scale, and which messages were held out)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import DATA_DIR, cosines, get_device, load_banking77, make_head

SEED = 0
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
VAL_FRACTION = 0.2


def clm_loss(msg_head, act_head, msg_x, act_x, ids, logit_scale):
    """The in-batch contrastive loss.

    msg_x : [B, 1024] raw Qwen vectors of B messages
    act_x : [B, 1024] raw Qwen vectors of the intent that is right for each message
    ids   : [B]       the intent number of each pair (to spot duplicates)
    """
    zm = F.normalize(msg_head(msg_x), dim=1)               # [B, 256]
    za = F.normalize(act_head(act_x), dim=1)               # [B, 256]
    logits = logit_scale.exp() * (zm @ za.T)               # [B, B]

    # If two pairs in the batch use the SAME intent, one row's "wrong answer" is
    # actually right. Hide those cells with -inf (softmax gives them 0%).
    same = ids[:, None] == ids[None, :]
    not_self = ~torch.eye(len(ids), dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(same & not_self, float("-inf"))

    labels = torch.arange(len(ids), device=logits.device)  # correct column = own row
    loss_m2a = F.cross_entropy(logits, labels)             # each message picks its intent
    loss_a2m = F.cross_entropy(logits.T, labels)           # each intent picks its message
    return (loss_m2a + loss_a2m) / 2


@torch.no_grad()
def accuracy(msg_head, act_head, msg_x, all_act_x, labels):
    """Pick the best of ALL 77 intents for each message."""
    msg_head.eval(); act_head.eval()
    scores = cosines(msg_head(msg_x), act_head(all_act_x))
    return (scores.argmax(dim=1) == labels).float().mean().item()


if __name__ == "__main__":
    torch.manual_seed(SEED)
    device = get_device()
    _, train_labels, _, test_labels, names = load_banking77()

    train_x = torch.load(DATA_DIR / "train_embeddings.pt").to(device)
    test_x = torch.load(DATA_DIR / "test_embeddings.pt").to(device)
    label_x = torch.load(DATA_DIR / "label_embeddings.pt").to(device)
    train_labels, test_labels = train_labels.to(device), test_labels.to(device)

    # Hold out 20% of the training messages as a validation set. We use it to
    # compare ideas; the test set stays untouched until the very end.
    perm = torch.randperm(len(train_x), device=device)
    n_val = int(VAL_FRACTION * len(train_x))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    val_x, val_labels = train_x[val_idx], train_labels[val_idx]
    fit_x, fit_labels = train_x[fit_idx], train_labels[fit_idx]

    msg_head, act_head = make_head().to(device), make_head().to(device)

    # The scale is stored as a LOG and exponentiated when used. Adam moves every
    # parameter by roughly lr per step, so a log-parameter changes the scale by a
    # fixed PERCENTAGE per step and can travel far; a plain parameter could not.
    logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=device))

    # IMPORTANT: build the optimizer AFTER creating the heads, and include the
    # scale. An optimizer only updates the tensors it was given.
    params = list(msg_head.parameters()) + list(act_head.parameters()) + [logit_scale]
    optimizer = torch.optim.AdamW(params, lr=LR)

    for epoch in range(EPOCHS):
        msg_head.train(); act_head.train()
        order = torch.randperm(len(fit_x), device=device)
        for start in range(0, len(order), BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            ids = fit_labels[idx]
            loss = clm_loss(msg_head, act_head, fit_x[idx], label_x[ids], ids, logit_scale)

            optimizer.zero_grad()      # 1. forget the previous step's gradients
            loss.backward()            # 2. compute how each weight affects the loss
            optimizer.step()           # 3. nudge every weight downhill
            logit_scale.data.clamp_(max=math.log(100))   # safety cap: scale <= 100

        acc = accuracy(msg_head, act_head, val_x, label_x, val_labels)
        print(f"epoch {epoch + 1:2d} | loss {loss.item():.4f} | "
              f"val accuracy {acc:.1%} | scale {logit_scale.exp().item():.2f}")

    print(f"test accuracy: {accuracy(msg_head, act_head, test_x, label_x, test_labels):.1%}")

    torch.save({
        "msg_head": msg_head.state_dict(),
        "act_head": act_head.state_dict(),
        "logit_scale": logit_scale.detach().cpu(),
        "val_idx": val_idx.cpu(),     # so later scripts use the SAME validation split
        "fit_idx": fit_idx.cpu(),
    }, DATA_DIR / "clm_heads.pt")
    print("saved", DATA_DIR / "clm_heads.pt")
