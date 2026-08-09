import torch
import torch.nn.functional as F
import math


class KVCacheAttention:
    """
    最朴素的 KV cache: 预分配一段连续显存, 每来一个 token 就 append 它的 K/V.
    单序列、单头, 没有 batch/多头的复杂度.

    这样设计的动机: 自回归解码时, 每个新 token 只关心"自己和过去"的 K/V.
    如果不用 cache, 每一步都得对所有历史 token 重新算 K/V (重复工作).
    把历史 K/V 缓存起来, 每步只算新 token 的 K/V, 复用缓存即可.
    """

    def __init__(self, max_seq_len: int, d_k: int, d_v: int):
        # 预分配缓存: 形状 (max_seq_len, d), 初始全零
        # 注意是预分配, 不是逐步扩容 — 简单起见一次开够
        self.k_cache = torch.zeros(max_seq_len, d_k)
        self.v_cache = torch.zeros(max_seq_len, d_v)
        self.len = 0                       # 当前缓存了几个 token

    def step(self, q, k_new, v_new):
        """
        处理一个新 token.

        参数:
            q:     (d_k,)  当前 token 的 query
            k_new: (d_k,)  当前 token 的 key
            v_new: (d_v,)  当前 token 的 value

        返回:
            out: (d_v,)  当前 token 的 attention 输出

        步骤:
            1. 把 k_new, v_new 写到 cache 第 self.len 个位置
               提示: self.k_cache[self.len] = k_new  (单行写入)
            2. self.len += 1
            3. 从 cache 取出"截至当前"的所有 K/V:
               K_now = self.k_cache[:self.len]    # (len, d_k)
               V_now = self.v_cache[:self.len]    # (len, d_v)
            4. 用 q 对 K_now / V_now 做 attention. 注意:
               - q 是 1D (d_k,), K_now 是 2D (len, d_k)
               - scores = q @ K_now.T / sqrt(d_k)  → (len,)
               - weights = softmax(scores, dim=-1) → (len,)
               - out = weights @ V_now              → (d_v,)
               - 不需要 causal mask! 因为 cache 里只有 <= 当前 token 的 K/V
        """
        self.k_cache[self.len] = k_new
        self.v_cache[self.len] = v_new
        self.len += 1
        k_now = self.k_cache[:self.len]
        v_now = self.v_cache[:self.len]
        scores = q @ k_now.T / k_new.shape[0] ** 0.5
        weights = F.softmax(scores)
        output = weights @ v_now
        
        return output


if __name__ == "__main__":
    torch.manual_seed(0)
    seq_len, d_k, d_v = 16, 64, 64
    Q = torch.randn(seq_len, d_k)
    K = torch.randn(seq_len, d_k)
    V = torch.randn(seq_len, d_v)

    # ----- 参考: 一次性算 causal attention (不使用 cache) -----
    scores = Q @ K.T / math.sqrt(d_k)                       # (seq_len, seq_len)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    scores = scores.masked_fill(mask, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    ref_out = weights @ V                                  # (seq_len, d_v)

    # ----- 你的实现: 逐步解码, 每步喂一个 token -----
    cache = KVCacheAttention(max_seq_len=seq_len, d_k=d_k, d_v=d_v)
    outs = []
    for t in range(seq_len):
        out = cache.step(Q[t], K[t], V[t])                  # 第 t 步: query t 只能看到 0..t
        outs.append(out)
    out = torch.stack(outs)                                # (seq_len, d_v)

    err = (out - ref_out).abs().max().item()
    print(f"max abs err: {err:.2e}")
    assert err < 1e-5, "跟 causal attention 对不上"

    print("通过 ✓  -- 逐步 cache 解码 == 一次性 causal attention")
