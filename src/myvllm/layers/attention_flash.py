import torch
import torch.nn.functional as F
import math


def naive_attention(Q, K, V):
    """
    朴素 attention: 显式构造完整的 (seq_q, seq_k) attention 矩阵.
    显存占用 O(seq_q * seq_k), 长序列会爆.
    等价于 softmax(Q @ K^T / sqrt(d_k)) @ V
    """
    d_k = Q.shape[-1]
    scores = Q @ K.T / math.sqrt(d_k)        # (seq_q, seq_k)
    weights = F.softmax(scores, dim=-1)       # (seq_q, seq_k) ← 完整矩阵, 占显存
    return weights @ V                         # (seq_q, d_v)


def flash_attention(Q, K, V, block_size_N: int = 32):
    """
    Flash attention (PyTorch 版, 只 block K/V, 不 block Q).
    数学上完全等价于 naive_attention, 但显存只占 O(seq_q * block_size_N),
    因为不显式构造完整的 (seq_q, seq_k) 矩阵.

    输入:
        Q: (seq_q, d_k)
        K: (seq_k, d_k)
        V: (seq_k, d_v)
        block_size_N: 每次处理 K/V 的多少个 token
    输出:
        out: (seq_q, d_v)

    算法 (online softmax):
        初始化 (每个 query):
            m   = -inf, shape (seq_q,)        # running max, 用于数值稳定
            l   = 0,     shape (seq_q,)        # running 分母 (softmax 的 sum)
            acc = 0,     shape (seq_q, d_v)    # 输出累加器

        for 每个 K_block, V_block (沿 seq_k 维切, 每块 block_size_N):
            scores = Q @ K_block.T / sqrt(d_k)     # (seq_q, block_size_N)

            # ----- online softmax 更新 (核心!) -----
            m_block = scores.max(dim=-1).values    # (seq_q,)  本块的最大值
            m_new   = torch.maximum(m, m_block)    # (seq_q,)  新的全局 max

            alpha = torch.exp(m - m_new)           # (seq_q,)  旧 acc/l 的缩放因子
                                                   #   exp(-inf) = 0, 所以第一次循环把 acc/l 归零
            p = torch.exp(scores - m_new[:, None]) # (seq_q, block_size_N)  本块的"未归一化权重"

            acc = alpha[:, None] * acc + p @ V_block    # 更新累加器: 旧 acc 缩放后 + 新块贡献
            l   = alpha * l + p.sum(dim=-1)             # 更新分母
            m   = m_new                                 # 更新 max

        out = acc / l[:, None]                  # 最终归一化 (除以分母)
        return out
    """
    seq_q, d_k, d_v = V.shape[0], K.shape[-1], V.shape[-1]
    m = torch.full((seq_q, ), float('-inf'))
    l = torch.zeros(seq_q)
    acc = torch.zeros(seq_q, d_v)
    for k_block, v_block in zip(torch.split(K, block_size_N, dim=0), torch.split(V, block_size_N, dim=0)):
        scores = Q @ k_block.T / math.sqrt(d_k)
        m_new = scores.max(dim=-1).values
        m_new = torch.maximum(m, m_new)
        alpha = torch.exp(m - m_new)

        p = torch.exp(scores - m_new[:, None])
        acc = p @ v_block + acc * alpha[:, None]
        l = l * alpha + p.sum(dim=-1)
        m = m_new

    return acc / l[:, None]


if __name__ == "__main__":
    torch.manual_seed(0)
    seq_q, seq_k, d_k, d_v = 64, 64, 64, 64
    Q = torch.randn(seq_q, d_k)
    K = torch.randn(seq_k, d_k)
    V = torch.randn(seq_k, d_v)

    # 参考: 朴素 attention
    ref = naive_attention(Q, K, V)

    # 你的实现: flash attention, 试不同 block_size
    for block_size in [8, 16, 32, 64, 128]:
        out = flash_attention(Q, K, V, block_size_N=block_size)
        err = (out - ref).abs().max().item()
        print(f"block_size={block_size:3d}  max abs err: {err:.2e}")
        assert err < 1e-5, f"block_size={block_size} 没过"

    print("全部通过 ✓  -- flash attention == naive attention")
