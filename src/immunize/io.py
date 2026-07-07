import numpy as np
import torch
from PIL import Image, ImageOps


def load_image(file) -> torch.Tensor:
    """Load an image into a [3,H,W] float32 tensor in [0,1].

    Strips EXIF/metadata (via exif_transpose + RGB conversion, no exif is
    carried forward) and resizes so the long side is <= 512px.
    """
    img = Image.open(file)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")

    w, h = img.size
    long_side = max(w, h)
    if long_side > 512:
        scale = 512 / long_side
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)

    arr = np.asarray(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


def save_png(tensor: torch.Tensor, path) -> None:
    """Save a [3,H,W] float32 tensor in [0,1] as a lossless, metadata-free PNG."""
    x = tensor.detach().cpu()
    x = (x * 255.0).round().clamp(0, 255).to(torch.uint8)
    arr = x.permute(1, 2, 0).numpy()
    img = Image.fromarray(arr, mode="RGB")
    img.save(path, format="PNG")
