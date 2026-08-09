import torch
import torch.nn.functional as F
import math


def multi_head_attention(Q, K, V, is_causal: bool = False):
    """
    多头注意力, 可选 causal mask.
    Q/K/V 已经被拆成多头形式, 你只负责 attention 计算 (不用做 QKV 投影/reshape).

    输入 shape (都是 4D):
        Q: (batch, num_heads, seq_q, head_dim)
        K: (batch, num_heads, seq_k, head_dim)
        V: (batch, num_heads, seq_k, head_dim)
    输出 shape:
        (batch, num_heads, seq_q, head_dim)

    数学:
        scores  = Q @ K^T / sqrt(head_dim)   # (batch, num_heads, seq_q, seq_k)
        if is_causal:
            把 scores 里 j > i 的位置 (上三角) 屏蔽成 -inf, 防止看到未来 token
        weights = softmax(scores, dim=-1)
        output  = weights @ V                # (batch, num_heads, seq_q, head_dim)

    提示:
        - 4D 张量做 `@`, PyTorch 会自动做 batched matmul (最后两维当矩阵, 前面广播)
        - 除以 sqrt(head_dim), 不是 sqrt(d_k) — 注意是 head_dim
        - causal mask 的两种常见写法:
            (a) 用 torch.triu/torch.tril 生成一个 (seq_q, seq_k) 的布尔矩阵
            (b) 用 torch.ones(...).triu(diagonal=1) 之类
          然后 scores.masked_fill(mask, float('-inf'))
        - 生成 mask 时记得搬到 scores 同一个 device 上
    """
    seq_q, seq_k = Q.shape[2], K.shape[2]
    d_k = K.shape[-1]
    scores = Q @ K.mT / math.sqrt(d_k)
    if is_causal:
        mask = torch.triu(torch.ones(seq_q, seq_k), diagonal=1).bool()
        scores.masked_fill_(mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    output = weights @ V
    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, num_heads, seq_q, head_dim = 2, 4, 8, 64
    seq_k = seq_q  # self-attention 时相同
    Q = torch.randn(batch, num_heads, seq_q, head_dim)
    K = torch.randn(batch, num_heads, seq_k, head_dim)
    V = torch.randn(batch, num_heads, seq_k, head_dim)

    # 测试 1: 不带 causal mask
    out = multi_head_attention(Q, K, V, is_causal=False)
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=False)
    err = (out - ref).abs().max().item()
    print(f"[non-causal] max abs err: {err:.2e}")
    assert err < 1e-5, "non-causal 没过"

    # 测试 2: 带 causal mask
    out = multi_head_attention(Q, K, V, is_causal=True)
    ref = F.scaled_dot_product_attention(Q, K, V, is_causal=True)
    err = (out - ref).abs().max().item()
    print(f"[causal]     max abs err: {err:.2e}")
    assert err < 1e-5, "causal 没过"

    print("全部通过 ✓")
