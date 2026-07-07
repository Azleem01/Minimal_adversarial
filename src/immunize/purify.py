import io as io_lib

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from .metrics import embedding_shift


def jpeg_compress(x01: torch.Tensor, quality: int) -> torch.Tensor:
    """Round-trip a [3,H,W] [0,1] tensor through an in-memory JPEG at the given quality."""
    device = x01.device
    x = x01.detach().cpu()
    arr = (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    img = Image.fromarray(arr, mode="RGB")

    buffer = io_lib.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    decoded = Image.open(buffer).convert("RGB")

    out = np.asarray(decoded).astype(np.float32) / 255.0
    return torch.from_numpy(out).permute(2, 0, 1).contiguous().to(device)


def gaussian_blur(x01: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur a [3,H,W] or [B,3,H,W] [0,1] tensor with the given sigma."""
    if sigma <= 0:
        return x01
    kernel_size = max(3, int(2 * round(3 * sigma) + 1))
    return TF.gaussian_blur(x01, kernel_size=kernel_size, sigma=sigma)


def downscale_upscale(x01: torch.Tensor, factor: float) -> torch.Tensor:
    """Downscale a [3,H,W] or [B,3,H,W] [0,1] tensor by `factor` then upscale back."""
    squeeze_back = x01.dim() == 3
    x = x01.unsqueeze(0) if squeeze_back else x01

    _, _, h, w = x.shape
    small_h = max(1, round(h / factor))
    small_w = max(1, round(w / factor))

    down = F.interpolate(
        x, size=(small_h, small_w), mode="bilinear", align_corners=False, antialias=True
    )
    up = F.interpolate(down, size=(h, w), mode="bilinear", align_corners=False, antialias=True)
    return up.squeeze(0) if squeeze_back else up


def robustness_sweep(
    surrogate,
    clean01: torch.Tensor,
    adv01: torch.Tensor,
    jpeg_qualities=(90, 70, 50, 30, 10),
    blur_sigmas=(0.5, 1.0, 2.0, 3.0, 4.0),
    downscale_factors=(1.5, 2.0, 3.0, 4.0),
) -> dict:
    """Measure how much embedding_shift survives each purifier across a budget sweep.

    Returns {"baseline": float, "jpeg": [(quality, surviving_shift), ...],
    "blur": [(sigma, surviving_shift), ...], "downscale": [(factor, surviving_shift), ...]}.
    """
    baseline = embedding_shift(surrogate, clean01, adv01).item()

    results = {"baseline": baseline, "jpeg": [], "blur": [], "downscale": []}

    for quality in jpeg_qualities:
        purified = jpeg_compress(adv01, quality)
        shift = embedding_shift(surrogate, clean01, purified).item()
        results["jpeg"].append((quality, shift))

    for sigma in blur_sigmas:
        purified = gaussian_blur(adv01, sigma)
        shift = embedding_shift(surrogate, clean01, purified).item()
        results["blur"].append((sigma, shift))

    for factor in downscale_factors:
        purified = downscale_upscale(adv01, factor)
        shift = embedding_shift(surrogate, clean01, purified).item()
        results["downscale"].append((factor, shift))

    return results
