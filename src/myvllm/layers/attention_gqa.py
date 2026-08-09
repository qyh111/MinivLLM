import torch
import torch.nn.functional as F
import math


def grouped_query_attention(Q, K, V, is_causal: bool = False):
    """
    GQA (Grouped Query Attention): Q 有 num_heads 个头, K/V 只有 num_kv_heads 个头
    (num_kv_heads <= num_heads). 每个 KV head 被 group_size 个 Q head 共用.

    输入:
        Q: (batch, num_heads,      seq_q, head_dim)
        K: (batch, num_kv_heads,   seq_k, head_dim)   # 头数比 Q 少
        V: (batch, num_kv_heads,   seq_k, head_dim)
    输出:
        (batch, num_heads, seq_q, head_dim)

    思路:
        1. 把 K/V 从 num_kv_heads 扩展到 num_heads (复制 group_size 份)
        2. 调用普通的 multi-head attention (你第 2 步写过的那个逻辑)

    提示:
        group_size = num_heads // num_kv_heads
        K_expanded = K.repeat_interleave(group_size, dim=1)  # (batch, num_heads, seq_k, head_dim)
        # repeat_interleave 沿 dim=1 把每个 head 连续重复 group_size 次
        # 这正好对应 "Q head i 用 K head i // group_size" 的映射
    """
    num_heads, num_kv_heads, head_dim, seq_q = Q.shape[1], K.shape[1], K.shape[-1], Q.shape[2]
    group_size = num_heads // num_kv_heads
    k_expanded = K.repeat_interleave(group_size, dim=1)
    v_expanded = V.repeat_interleave(group_size, dim=1)
    scores = Q @ k_expanded.mT / math.sqrt(head_dim)
    if is_causal:
        mask = torch.triu(torch.ones(seq_q, seq_k), diagonal=1).bool()
        scores.masked_fill_(mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    return weights @ v_expanded


if __name__ == "__main__":
    torch.manual_seed(0)
    batch, num_heads, seq_q, head_dim = 2, 4, 8, 64
    num_kv_heads = 2                                  # GQA: 4 // 2 = 2, 每 2 个 Q 共用 1 个 KV
    group_size = num_heads // num_kv_heads
    seq_k = seq_q

    Q = torch.randn(batch, num_heads,    seq_q, head_dim)
    K = torch.randn(batch, num_kv_heads, seq_k, head_dim)
    V = torch.randn(batch, num_kv_heads, seq_k, head_dim)

    # ----- 参考: 用另一种方法手动扩展 K/V (索引法, 跟 repeat_interleave 等价但写法不同) -----
    # Q head i 对应 KV head i // group_size
    kv_head_indices = torch.tensor([i // group_size for i in range(num_heads)])
    K_expanded_ref = K[:, kv_head_indices]            # (batch, num_heads, seq_k, head_dim)
    V_expanded_ref = V[:, kv_head_indices]
    ref_non_causal = F.scaled_dot_product_attention(Q, K_expanded_ref, V_expanded_ref, is_causal=False)
    ref_causal     = F.scaled_dot_product_attention(Q, K_expanded_ref, V_expanded_ref, is_causal=True)

    # ----- 你的实现 -----
    out_non_causal = grouped_query_attention(Q, K, V, is_causal=False)
    out_causal     = grouped_query_attention(Q, K, V, is_causal=True)

    err_nc = (out_non_causal - ref_non_causal).abs().max().item()
    err_c  = (out_causal     - ref_causal).abs().max().item()
    print(f"[GQA non-causal] max abs err: {err_nc:.2e}")
    print(f"[GQA causal]     max abs err: {err_c:.2e}")
    assert err_nc < 1e-5, "non-causal 没过"
    assert err_c  < 1e-5, "causal 没过"

    # ----- MQA: num_kv_heads = 1, 所有 Q head 共用一个 KV head -----
    num_kv_heads_mqa = 1
    K_mqa = torch.randn(batch, num_kv_heads_mqa, seq_k, head_dim)
    V_mqa = torch.randn(batch, num_kv_heads_mqa, seq_k, head_dim)
    kv_head_indices_mqa = torch.tensor([i // (num_heads // num_kv_heads_mqa) for i in range(num_heads)])
    K_expanded_mqa = K_mqa[:, kv_head_indices_mqa]
    V_expanded_mqa = V_mqa[:, kv_head_indices_mqa]
    ref_mqa = F.scaled_dot_product_attention(Q, K_expanded_mqa, V_expanded_mqa, is_causal=True)

    out_mqa = grouped_query_attention(Q, K_mqa, V_mqa, is_causal=True)
    err_mqa = (out_mqa - ref_mqa).abs().max().item()
    print(f"[MQA causal]     max abs err: {err_mqa:.2e}")
    assert err_mqa < 1e-5, "MQA 没过"

    print("全部通过 ✓  -- GQA / MQA 都对")
