"""Attention on cards without the flash kernel (T4). transformers 5 hands grouped key/value heads to torch as they are; of the fused kernels only flash takes them, so a T4 falls back to the "math" kernel: fp32, and memory that grows with the square of the text length. With the heads repeated first, torch uses its memory-efficient kernel. Same function, other kernel."""
import torch, torch.nn.functional as F


def repeat_heads():
    from transformers.integrations import sdpa_attention as s
    assert callable(s.use_gqa_in_sdpa); s.use_gqa_in_sdpa = lambda *a, **k: False


def fix(device):
    """Repeats the heads if the card has no flash kernel; returns the name of the kernel that such a card then uses."""
    if torch.device(device).type != 'cuda' or torch.cuda.is_bf16_supported(including_emulation=False): return 'unchanged'
    from torch.nn.attention import SDPBackend, sdpa_kernel
    repeat_heads(); x = torch.randn(2, 4, 64, 32, device=device, dtype=torch.float16)
    try:
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION): F.scaled_dot_product_attention(x, x, x, is_causal=True)
        return 'memory-efficient'
    except RuntimeError: return 'math'
