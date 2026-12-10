"""Bigram language model: the baseline from the lecture.

Each character is scored by a lookup table that depends only on that
character, not on any earlier context. The training loss is a floor the
transformer has to beat.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

from config import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    bigram_eval_interval,
    bigram_learning_rate,
    bigram_max_iters,
    device,
    eval_iters,
    seed,
)
from data import decode, get_batch, prepare_data


class BigramLanguageModel(nn.Module):
    """Predict the next character from the current character alone."""

    def __init__(self, vocab_size):
        super().__init__()
        # Row i is the vector of logits for "what comes after character i".
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx: (batch, time) integer character ids.
        logits = self.token_embedding_table(idx)  # (batch, time, vocab)

        loss = None
        if targets is not None:
            b, t, c = logits.shape
            # cross_entropy wants class scores shaped (N, C) and targets (N,).
            loss = F.cross_entropy(logits.view(b * t, c), targets.view(b * t))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Append tokens one at a time by sampling the next-character distribution."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """Average the loss over several random batches, in eval mode."""
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split, train_data, val_data)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_checkpoint(model, vocab_size, stoi, itos):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / "bigram.pt"
    torch.save(
        {
            "model_type": "bigram",
            "model_state": model.state_dict(),
            "vocab_size": vocab_size,
            "stoi": stoi,
            "itos": itos,
        },
        path,
    )
    return path


def train():
    torch.manual_seed(seed)
    bundle = prepare_data()
    model = BigramLanguageModel(bundle["vocab_size"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=bigram_learning_rate)

    print(f"device: {device}")
    print(f"vocab: {bundle['vocab_size']}  parameters: {sum(p.numel() for p in model.parameters())}")

    history = []
    for step in range(bigram_max_iters + 1):
        if step % bigram_eval_interval == 0 or step == bigram_max_iters:
            losses = estimate_loss(model, bundle["train_data"], bundle["val_data"])
            history.append((step, losses["train"], losses["val"]))
            print(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}")

        if step == bigram_max_iters:
            break

        x, y = get_batch("train", bundle["train_data"], bundle["val_data"])
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    path = save_checkpoint(model, bundle["vocab_size"], bundle["stoi"], bundle["itos"])
    write_results(model, bundle["stoi"], bundle["itos"], history)
    print(f"saved {path}")
    return history


def write_results(model, stoi, itos, history):
    """Store the loss curve and two generated samples for the README."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["step\ttrain_loss\tval_loss"]
    for step, train_loss, val_loss in history:
        lines.append(f"{step}\t{train_loss:.4f}\t{val_loss:.4f}")
    (RESULTS_DIR / "bigram_loss.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    model.eval()
    prompts = ["\n", "ROMEO:"]
    chunks = []
    for prompt in prompts:
        ids = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=400)[0].tolist()
        chunks.append(f"--- prompt {prompt!r} ---\n{decode(out, itos)}\n")
    (RESULTS_DIR / "bigram_samples.txt").write_text("\n".join(chunks), encoding="utf-8")


if __name__ == "__main__":
    train()
