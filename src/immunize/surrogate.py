import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class CLIPSurrogate(nn.Module):
    """Frozen OpenAI CLIP ViT-L/14 surrogate with a differentiable embed() path."""

    def __init__(self, device: torch.device | None = None):
        super().__init__()
        self.device = device or get_device()

        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai"
        )
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor(_CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_CLIP_STD).view(1, 3, 1, 1))
        self.to(self.device)

    def embed(self, x01: torch.Tensor) -> torch.Tensor:
        """Embed a [3,H,W] or [B,3,H,W] tensor in [0,1]; returns L2-normalized embeddings."""
        if x01.dim() == 3:
            x01 = x01.unsqueeze(0)
        x01 = x01.to(self.device)

        x = F.interpolate(
            x01, size=(224, 224), mode="bilinear", align_corners=False, antialias=True
        )
        x = (x - self.mean) / self.std

        features = self.model.encode_image(x)
        return F.normalize(features, dim=-1)
