"""Step 1: train the two heads with the final loss and save everything route() needs.

Final loss = masked twins + rows and columns (Chapter 6). The seed is the one with the
best VALIDATION accuracy out of seeds 0-4 (see 02_loss_ablation.py), never chosen on test.

Writes data/clm_mini.pt: both heads, the log scale, the cached intent vectors (names),
and the encoder/pooling choices (the heads are only valid with the same ones).

    python 01_train_and_save.py
"""
import torch
import torch.nn.functional as F

from common import DATA, accuracy, load_banking77, load_vectors, split_train_val, top1_scores, train_heads

SEED = 2

if __name__ == "__main__":
    x, xt, label_x = load_vectors()
    _, y, _, yt, names = load_banking77()
    tr, va = split_train_val(len(x), SEED)
    msg_head, act_head, log_scale = train_heads(x[tr], y[tr], label_x, SEED)

    with torch.no_grad():
        for name, xs, ys in [("train", x[tr], y[tr]), ("validation", x[va], y[va]), ("test", xt, yt)]:
            s = top1_scores(msg_head, act_head, xs, label_x)
            print(f"{name:<10} top-1 {accuracy(s, ys):.2f}%   top-3 {accuracy(s, ys, 3):.2f}%   top-5 {accuracy(s, ys, 5):.2f}%")
        action_vectors = F.normalize(act_head(label_x), dim=1)          # cached once: [77, 256]
    print("logit scale:", round(log_scale.exp().item(), 2))

    torch.save({
        "msg_head": msg_head.state_dict(), "act_head": act_head.state_dict(),
        "log_scale": log_scale.detach().clone(), "action_vectors": action_vectors, "names": names,
        "encoder": "Qwen/Qwen3-0.6B", "pooling": "last_token", "val_idx": va,
    }, DATA / "clm_mini.pt")
    print("saved", DATA / "clm_mini.pt")
