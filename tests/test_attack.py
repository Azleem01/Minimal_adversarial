import pytest
import torch

from immunize.attack import pgd_untargeted
from immunize.metrics import embedding_shift
from immunize.surrogate import CLIPSurrogate


@pytest.fixture(scope="module")
def surrogate():
    return CLIPSurrogate()


def test_pgd_stays_within_epsilon_and_range(surrogate):
    torch.manual_seed(0)
    image = torch.rand(3, 64, 64)
    eps = 8

    adv = pgd_untargeted(image, surrogate, epsilon=eps, alpha=2, iters=10)

    assert adv.shape == image.shape
    assert adv.min() >= 0.0 - 1e-6
    assert adv.max() <= 1.0 + 1e-6

    diff = (adv.cpu() - image).abs().max().item()
    assert diff <= eps / 255.0 + 1e-4


def test_embedding_shift_grows_with_iterations(surrogate):
    torch.manual_seed(0)
    image = torch.rand(3, 64, 64)

    adv_few = pgd_untargeted(image, surrogate, epsilon=8, alpha=2, iters=5)
    adv_many = pgd_untargeted(image, surrogate, epsilon=8, alpha=2, iters=40)

    shift_few = embedding_shift(surrogate, image, adv_few).item()
    shift_many = embedding_shift(surrogate, image, adv_many).item()

    assert shift_many > shift_few
    assert shift_many > 0.05
