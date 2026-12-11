"""Character-level GPT.

Built up the same way as the lecture: one causal attention head, then
several heads, then a transformer block with a feed-forward network,
residual connections, and layer norm.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F

from config import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    block_size,
    device,
    dropout,
    eval_interval,
    eval_iters,
    learning_rate,
    max_iters,
    n_embd,
    n_head,
    n_layer,
    seed,
)
from data import decode, get_batch, prepare_data


class Head(nn.Module):
    """One head of causal self-attention.

    A token emits a query (what it is looking for), a key (what it offers),
    and a value (what it will pass on). Attention weights are the scaled
    dot products of queries and keys. The causal mask sets future positions
    to -inf before the softmax, so a token can only use itself and the past.
    """

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # tril[t, k] is 1 when position k is allowed to influence position t.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        k = self.key(x)      # (B, T, head_size)
        q = self.query(x)    # (B, T, head_size)
        # Scale by 1/sqrt(d) so the dot products stay small enough for softmax.
        weights = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (B, T, T)
        weights = weights.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        v = self.value(x)
        return weights @ v  # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """Run several attention heads and mix their outputs.

    Each head has its own key, query, and value projections, so the heads
    can look for different relationships. Concatenating on the channel
    axis and projecting back to n_embd keeps the residual stream the same
    width as the input.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class ParallelMultiHeadAttention(nn.Module):
    """Multi-head attention with every head computed in one batched matmul.

    This is the same weighted average as MultiHeadAttention. The heads are
    an extra dimension of Q, K, and V, so one matrix multiply covers all of
    them. The trained model still uses MultiHeadAttention; this class is the
    lecture's "combine the heads" exercise and is checked by
    src/compare_attention.py.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = n_head
        self.head_size = n_embd // n_head
        # One projection emits query, key, and value for every head.
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x):
        b, t, c = x.shape
        q, k, v = self.qkv(x).split(c, dim=-1)
        q = q.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_size).transpose(1, 2)
        weights = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        weights = weights.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """Position-wise network that follows attention inside a block.

    Attention moves information between tokens. This layer then processes
    each token on its own, expanding to 4x the embedding size and back.
    """

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-norm transformer block: attention, then feed-forward.

    Layer norm is applied before each sublayer. The sublayer output is
    added back onto the input (a residual connection) so the block can
    start close to the identity and the gradient has a clear path through.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    """Token embeddings, learned positions, a stack of blocks, and a logit head."""

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.shape
        token_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(t, device=idx.device))
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            b, t, c = logits.shape
            loss = F.cross_entropy(logits.view(b * t, c), targets.view(b * t))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """Sample new characters, keeping only the last block_size tokens of context."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


def build_model(vocab_size):
    return GPTLanguageModel(vocab_size, n_embd, n_head, n_layer, block_size, dropout)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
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


def save_checkpoint(model, bundle):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / "gpt.pt"
    torch.save(
        {
            "model_type": "gpt",
            "model_state": model.state_dict(),
            "vocab_size": bundle["vocab_size"],
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "block_size": block_size,
            "dropout": dropout,
            "stoi": bundle["stoi"],
            "itos": bundle["itos"],
        },
        path,
    )
    return path


def write_results(model, stoi, itos, history):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["step\ttrain_loss\tval_loss"]
    for step, train_loss, val_loss in history:
        lines.append(f"{step}\t{train_loss:.4f}\t{val_loss:.4f}")
    (RESULTS_DIR / "gpt_loss.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    model.eval()
    prompts = ["\n", "ROMEO:"]
    chunks = []
    for prompt in prompts:
        ids = torch.tensor([[stoi[ch] for ch in prompt]], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=400)[0].tolist()
        chunks.append(f"--- prompt {prompt!r} ---\n{decode(out, itos)}\n")
    (RESULTS_DIR / "gpt_samples.txt").write_text("\n".join(chunks), encoding="utf-8")


def train():
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)

    bundle = prepare_data()
    model = build_model(bundle["vocab_size"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    n_params = sum(p.numel() for p in model.parameters())

    print(f"device: {device}")
    print(f"vocab: {bundle['vocab_size']}  parameters: {n_params}")

    history = []
    for step in range(max_iters + 1):
        if step % eval_interval == 0 or step == max_iters:
            losses = estimate_loss(model, bundle["train_data"], bundle["val_data"])
            history.append((step, losses["train"], losses["val"]))
            print(f"step {step:5d}  train {losses['train']:.4f}  val {losses['val']:.4f}")

        if step == max_iters:
            break

        x, y = get_batch("train", bundle["train_data"], bundle["val_data"])
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    path = save_checkpoint(model, bundle)
    write_results(model, bundle["stoi"], bundle["itos"], history)
    print(f"saved {path}")
    return history


if __name__ == "__main__":
    train()
