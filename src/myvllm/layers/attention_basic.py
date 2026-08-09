import torch
import torch.nn.functional as F


def scaled_dot_product_attention(Q, K, V):
    """
    最朴素的 scaled dot-product attention. 单头、无 batch、无 mask.

    数学定义:
        output = softmax(Q @ K^T / sqrt(d_k)) @ V

    输入 shape:
        Q: (seq_q, d_k)
        K: (seq_k, d_k)   # self-attention 时 seq_q == seq_k
        V: (seq_k, d_v)   # 通常 d_v == d_k, 但不强求
    输出 shape:
        (seq_q, d_v)

    提示: 主体逻辑三行就能写完 —— 1) 算 QK^T/sqrt(d_k)  2) softmax(-1)  3) 再 @ V
    """
    d_k = Q.shape[-1]

    scores = Q @ K.T / d_k ** 0.5
    weights = F.softmax(scores)
    output = weights @ V
    
    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    seq_len, d_k, d_v = 8, 64, 64
    Q = torch.randn(seq_len, d_k)
    K = torch.randn(seq_len, d_k)
    V = torch.randn(seq_len, d_v)

    out = scaled_dot_product_attention(Q, K, V)
    ref = F.scaled_dot_product_attention(Q, K, V)  # PyTorch 官方实现做对照
    print("max abs err:", (out - ref).abs().max().item())  # 应该接近 0
