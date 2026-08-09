import torch
import torch.nn.functional as F
import math


class PagedKVCache:
    """
    分页 KV cache: 把缓存切成固定大小的"块", 每个序列用一张 block_table
    记录自己用了哪些物理块. 这样不同长度的序列可以共享一个全局块池,
    按需分配/回收, 不会浪费显存.

    单序列、单头, 没有 batch/多头的复杂度, 但分页的核心机制完整.

    内存布局:
        k_pool: (num_blocks, block_size, d_k)   全局块池
        v_pool: (num_blocks, block_size, d_v)
        block_table: list[int]   本序列用到的物理块编号, 顺序排列
        len: int                  本序列当前已写入多少 token
    """

    def __init__(self, num_blocks: int, block_size: int, d_k: int, d_v: int):
        self.k_pool = torch.zeros(num_blocks, block_size, d_k)
        self.v_pool = torch.zeros(num_blocks, block_size, d_v)
        self.block_size = block_size
        self.free_blocks = list(range(num_blocks))   # 还没被占用的物理块编号
        self.block_table = []                         # 本序列占用的物理块编号
        self.len = 0                                  # 本序列已写入多少 token

    def _allocate_block(self):
        """从 free_blocks 弹一个块加到 block_table. 块不够时会抛错."""
        if not self.free_blocks:
            raise RuntimeError("No free blocks available")
        block_id = self.free_blocks.pop(0)
        self.block_table.append(block_id)

    def _write_token(self, k_new, v_new):
        logical_pos = self.len
        if logical_pos % self.block_size == 0:
            self._allocate_block()
        physical_block = self.block_table[-1]
        offset_in_block = logical_pos % self.block_size
        self.k_pool[physical_block, offset_in_block] = k_new
        self.v_pool[physical_block, offset_in_block] = v_new

    def _gather_kv(self):
        k_block_tensors, v_block_tensors = [], []
        for idx, block_id in enumerate(self.block_table):
            k_tensor = self.k_pool[block_id]
            v_tensor = self.v_pool[block_id]
            if idx == len(self.block_table) - 1:
                remainder = self.len % self.block_size
                if remainder > 0:
                    k_tensor = k_tensor[:remainder]
                    v_tensor = v_tensor[:remainder]
            k_block_tensors.append(k_tensor)
            v_block_tensors.append(v_tensor)
        k_now = torch.cat(k_block_tensors, dim=0)
        v_now = torch.cat(v_block_tensors, dim=0)
        return k_now, v_now

    def step(self, q, k_new, v_new):
        """
        q:     (d_k,)
        k_new: (d_k,)
        v_new: (d_v,)
        返回:  out (d_v,)
        """
        self._write_token(k_new, v_new)
        self.len += 1
        K_now, V_now = self._gather_kv()
        # attention: q (d_k,) @ K_now.T / sqrt(d_k) -> (len,)
        scores = q @ K_now.T / math.sqrt(K_now.shape[-1])
        weights = F.softmax(scores, dim=-1)
        return weights @ V_now


if __name__ == "__main__":
    torch.manual_seed(0)
    seq_len, d_k, d_v = 16, 64, 64
    block_size = 4          # 故意取小, 让分页效果明显 (4 个块, 每块 4 个 token)
    num_blocks = 8          # 全局只有 8 个块, 远大于一条序列需要的 4 个
    Q = torch.randn(seq_len, d_k)
    K = torch.randn(seq_len, d_k)
    V = torch.randn(seq_len, d_v)

    # 参考: 一次性 causal attention
    scores_ref = Q @ K.T / math.sqrt(d_k)
    mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
    scores_ref = scores_ref.masked_fill(mask, float('-inf'))
    ref_out = F.softmax(scores_ref, dim=-1) @ V    # (seq_len, d_v)

    # 你的实现: 用 paged cache 逐步解码
    cache = PagedKVCache(num_blocks=num_blocks, block_size=block_size, d_k=d_k, d_v=d_v)
    outs = []
    for t in range(seq_len):
        out = cache.step(Q[t], K[t], V[t])
        outs.append(out)
    out = torch.stack(outs)

    err = (out - ref_out).abs().max().item()
    print(f"max abs err: {err:.2e}")
    assert err < 1e-5, "跟 causal attention 对不上"
    print(f"block_table 最终占用: {cache.block_table}")   # 应该是 [0,1,2,3]
    print(f"free_blocks 剩余: {len(cache.free_blocks)}")    # 应该是 4
    print("通过 ✓  -- paged cache 解码 == causal attention")
