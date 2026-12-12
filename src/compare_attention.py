"""Show that looped heads and batched heads compute the same function.

Copies one set of weights into both modules (dropout off) and checks that
their outputs match. Then times a short training step of each. The batched
version is not a different model; it is the same attention, run in parallel.
"""

import time

import torch

from gpt import MultiHeadAttention, ParallelMultiHeadAttention


def copy_weights(looped, batched):
    """Pack the separate head matrices into the fused QKV projection."""
    with torch.no_grad():
        n_embd = batched.qkv.out_features // 3
        head_size = looped.heads[0].key.out_features
        q_rows, k_rows, v_rows = [], [], []
        for head in looped.heads:
            q_rows.append(head.query.weight)
            k_rows.append(head.key.weight)
            v_rows.append(head.value.weight)
        q = torch.cat(q_rows, dim=0)
        k = torch.cat(k_rows, dim=0)
        v = torch.cat(v_rows, dim=0)
        batched.qkv.weight.copy_(torch.cat([q, k, v], dim=0))
        batched.proj.weight.copy_(looped.proj.weight)
        batched.proj.bias.copy_(looped.proj.bias)
        if q.shape != (n_embd, n_embd) or head_size * len(looped.heads) != n_embd:
            raise RuntimeError("weight pack failed")


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_embd, n_head, block_size = 192, 6, 128
    looped = MultiHeadAttention(n_embd, n_head, block_size, dropout=0.0).to(device).eval()
    batched = ParallelMultiHeadAttention(n_embd, n_head, block_size, dropout=0.0).to(device).eval()
    copy_weights(looped, batched)

    x = torch.randn(8, block_size, n_embd, device=device)
    with torch.no_grad():
        a = looped(x)
        b = batched(x)
    gap = (a - b).abs().max().item()
    print(f"device: {device}")
    print(f"max absolute difference: {gap:.3e}")
    if gap > 1e-4:
        raise SystemExit("parallel attention does not match the loop of heads")

    steps = 20
    x = torch.randn(32, block_size, n_embd, device=device)
    y = torch.randn_like(x)

    def time_module(module):
        module.train()
        opt = torch.optim.AdamW(module.parameters(), lr=3e-4)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = (module(x) - y).pow(2).mean()
            loss.backward()
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    looped_t = MultiHeadAttention(n_embd, n_head, block_size, dropout=0.0).to(device)
    batched_t = ParallelMultiHeadAttention(n_embd, n_head, block_size, dropout=0.0).to(device)
    loop_s = time_module(looped_t)
    batch_s = time_module(batched_t)
    print(f"looped heads:  {loop_s:.3f}s for {steps} steps")
    print(f"batched heads: {batch_s:.3f}s for {steps} steps")


if __name__ == "__main__":
    main()
