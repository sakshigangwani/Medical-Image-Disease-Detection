import torch

from pneumonia.losses import FocalLoss


def test_focal_reduces_to_weighted_ce_when_gamma_zero():
    """With gamma=0 and no alpha, focal loss == cross-entropy."""
    logits = torch.randn(16, 2)
    target = torch.randint(0, 2, (16,))

    focal = FocalLoss(gamma=0.0)(logits, target)
    ce = torch.nn.functional.cross_entropy(logits, target)
    assert torch.allclose(focal, ce, atol=1e-5)


def test_focal_downweights_easy_examples():
    """A confident-correct example contributes less loss than a borderline one."""
    easy = torch.tensor([[10.0, -10.0]])   # very confident, correct
    hard = torch.tensor([[0.1, -0.1]])     # barely correct
    target = torch.tensor([0])

    loss_fn = FocalLoss(gamma=2.0)
    assert loss_fn(easy, target) < loss_fn(hard, target)


def test_focal_alpha_weights_positive_class():
    logits = torch.randn(8, 2)
    target = torch.ones(8, dtype=torch.long)
    weighted = FocalLoss(gamma=2.0, alpha=[0.25, 4.0])(logits, target)
    unweighted = FocalLoss(gamma=2.0)(logits, target)
    # Positive class up-weighted -> larger loss on all-positive batch.
    assert weighted > unweighted
