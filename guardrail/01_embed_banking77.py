"""Step 1: run the frozen Qwen model ONCE over everything and save the vectors.

Why? Qwen is frozen: the same text always gives the same vector. So there is no
reason to run it on every training step. We compute the vectors once (about
7 minutes on an Apple-silicon laptop) and train the small heads on the saved ones.

Creates, in guardrail/data/:
    train_embeddings.pt   [10003, 1024]  one vector per training message
    test_embeddings.pt    [3080, 1024]
    label_embeddings.pt   [77, 1024]     one vector per intent NAME ("card_arrival" ...)
"""
import time

import torch

from common import DATA_DIR, QwenEmbedder, get_device, load_banking77


def embed_all(embedder, texts, batch_size=64):
    chunks = []
    for start in range(0, len(texts), batch_size):
        chunks.append(embedder(texts[start:start + batch_size]))
        if (start // batch_size) % 20 == 0:
            print(f"  {start}/{len(texts)}")
    return torch.cat(chunks)


if __name__ == "__main__":
    device = get_device()
    print("device:", device)
    train_texts, _, test_texts, _, names = load_banking77()
    embedder = QwenEmbedder(device)

    t = time.time()
    # Intent names like "card_arrival" are embedded as plain text; underscores stay.
    torch.save(embed_all(embedder, names), DATA_DIR / "label_embeddings.pt")
    torch.save(embed_all(embedder, test_texts), DATA_DIR / "test_embeddings.pt")
    torch.save(embed_all(embedder, train_texts), DATA_DIR / "train_embeddings.pt")
    print(f"done in {time.time() - t:.0f}s, files are in {DATA_DIR}")
