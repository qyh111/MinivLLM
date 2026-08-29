"""Smoke-test the three Triton kernels in myvllm.layers.attention on NPU.

Verifies store_kvcache / flash_attention_prefill / paged_attention_decode
against naive torch references. Run inside the ascend container on a free NPU:
    python3 script/test_triton_npu.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch_npu

DEV = "npu:2"
torch.npu.set_device(2)
torch.manual_seed(0)

from myvllm.layers.attention import (
    store_kvcache,
    flash_attention_prefill,
    paged_attention_decode,
)

num_kv_heads, head_dim, block_size, num_blocks = 4, 128, 16, 4

# ---------- 1) store_kvcache ----------
num_tok = 8
key = torch.randn(num_tok, num_kv_heads, head_dim, device=DEV)
value = torch.randn(num_tok, num_kv_heads, head_dim, device=DEV)
k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, device=DEV)
v_cache = torch.zeros_like(k_cache)
slot_mapping = torch.arange(num_tok, device=DEV, dtype=torch.long)

store_kvcache(key, value, k_cache, v_cache, slot_mapping, block_size)
torch.npu.synchronize()

flat_k = k_cache.view(-1, num_kv_heads, head_dim)
assert torch.allclose(k_cache.view(-1, num_kv_heads, head_dim)[slot_mapping], key), "store_kvcache: K mismatch"
assert torch.allclose(v_cache.view(-1, num_kv_heads, head_dim)[slot_mapping], value), "store_kvcache: V mismatch"
print("store_kvcache            OK")

# ---------- 2) flash_attention_prefill ----------
tot, num_heads = 20, 8
q = torch.randn(tot, num_heads, head_dim, device=DEV)
k = torch.randn(tot, num_kv_heads, head_dim, device=DEV)
v = torch.randn(tot, num_kv_heads, head_dim, device=DEV)
cu = torch.tensor([0, 5, 13, 20], dtype=torch.int32, device=DEV)
scale = 0.125  # 1/sqrt(64), arbitrary but consistent with the reference

o = flash_attention_prefill(q, k, v, cu, scale, num_heads, num_kv_heads, head_dim)
torch.npu.synchronize()

seqlens = [int(cu[i + 1].item()) - int(cu[i].item()) for i in range(len(cu) - 1)]
off = 0
for L in seqlens:
    qs, ks, vs = q[off:off + L], k[off:off + L], v[off:off + L]
    for h in range(num_heads):
        kvh = h // (num_heads // num_kv_heads)
        scores = qs[:, h] @ ks[:, kvh].T * scale
        # causal: mask the upper triangle with -inf so softmax ignores future tokens
        scores = scores.masked_fill(torch.triu(torch.ones_like(scores), 1).bool(), float("-inf"))
        p = torch.softmax(scores, dim=-1)
        ref = p @ vs[:, kvh]
        assert torch.allclose(ref, o[off:off + L, h], atol=1e-3), f"flash mismatch seq_len={L} head={h}"
    off += L
print("flash_attention_prefill  OK")

# ---------- 3) paged_attention_decode (reads cache filled in test 1) ----------
batch = 4
query = torch.randn(batch, num_heads, head_dim, device=DEV)
ctx_lens = torch.tensor([8, 16, 7, 0], device=DEV, dtype=torch.long)
max_blocks = 4
block_tables = torch.tensor(
    [[0, 1, 1, 0], [0, 1, 2, 3], [1, 0, 0, 0], [2, 2, 2, 2]],
    device=DEV, dtype=torch.int32,
)

out = paged_attention_decode(
    query, k_cache, v_cache, block_tables, ctx_lens,
    scale, num_heads, num_kv_heads, head_dim, block_size,
)
torch.npu.synchronize()

for b in range(batch):
    L = int(ctx_lens[b].item())
    if L == 0:
        continue
    qb = query[b]
    for h in range(num_heads):
        kvh = h // (num_heads // num_kv_heads)
        kk = torch.cat([k_cache[int(block_tables[b, j])] for j in range(max_blocks)])[:L]
        vv = torch.cat([v_cache[int(block_tables[b, j])] for j in range(max_blocks)])[:L]
        qk = qb[h] @ kk[:, kvh].T * scale
        p = torch.softmax(qk, dim=-1)
        ref = p @ vv[:, kvh]
        assert torch.allclose(ref, out[b, h], atol=1e-3), f"paged mismatch batch={b} head={h}"
print("paged_attention_decode   OK")

print("\nAll triton kernels PASSED on NPU")