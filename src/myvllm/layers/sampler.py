import torch 
import torch.nn as nn

from myvllm.utils.compile import maybe_compile


class SamplerLayer(nn.Module):
    """
    A custom sampler layer that selects elements from the input tensor
    based on provided indices.
    """

    def __init__(self):
        super().__init__()

    @maybe_compile
    def forward(self, logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
        # out-of-place ops only: run_model executes under inference_mode, so the
        # compiled graph must not mutate its inference-tensor input (Inductor on
        # NPU rejects inplace updates to it; keep CUDA identical too)
        logits = logits / temperature.unsqueeze(-1)
        probs = torch.softmax(logits, dim=-1)
        noise = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
        sample_tokens = (probs / noise).argmax(dim=-1)
        return sample_tokens