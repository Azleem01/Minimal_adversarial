import torch
import torch.nn.functional as F


def pgd_untargeted(
    image01: torch.Tensor,
    surrogate,
    epsilon: float,
    alpha: float,
    iters: int,
) -> torch.Tensor:
    """Untargeted PGD that pushes embed(image+delta) away from embed(image).

    epsilon and alpha are given in x/255 units and converted to [0,1] scale here.
    Returns a detached adversarial tensor with the same shape/device as the input.
    """
    eps = epsilon / 255.0
    a = alpha / 255.0

    squeeze_back = image01.dim() == 3
    image = image01.unsqueeze(0) if squeeze_back else image01
    image = image.to(surrogate.device)

    clean_emb = surrogate.embed(image).detach()

    delta = torch.zeros_like(image, requires_grad=True)

    for _ in range(iters):
        adv = torch.clamp(image + delta, 0.0, 1.0)
        emb = surrogate.embed(adv)
        loss = F.cosine_similarity(emb, clean_emb).mean()
        loss.backward()

        with torch.no_grad():
            delta -= a * delta.grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_(torch.clamp(image + delta, 0.0, 1.0) - image)

        delta.grad.zero_()

    adv = torch.clamp(image + delta, 0.0, 1.0).detach()
    return adv.squeeze(0) if squeeze_back else adv
