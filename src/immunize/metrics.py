import torch
import torch.nn.functional as F
from torchmetrics.functional import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)


def _as_batch(x: torch.Tensor) -> torch.Tensor:
    return x.unsqueeze(0) if x.dim() == 3 else x


def ssim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return structural_similarity_index_measure(_as_batch(a), _as_batch(b), data_range=1.0)


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return peak_signal_noise_ratio(_as_batch(a), _as_batch(b), data_range=1.0)


def embedding_shift(surrogate, clean01: torch.Tensor, adv01: torch.Tensor) -> torch.Tensor:
    """1 - cosine_similarity(embed(clean), embed(adv)); higher = stronger shift."""
    clean_emb = surrogate.embed(clean01)
    adv_emb = surrogate.embed(adv01)
    return 1.0 - F.cosine_similarity(clean_emb, adv_emb).mean()
