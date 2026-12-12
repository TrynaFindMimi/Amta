import torch

from amta.losses import build_loss, distillation_loss, l1_loss, smooth_l1_loss, wing_loss


def make_pair():
    torch.manual_seed(3)
    prediction = torch.rand(4, 196) * 0.8 - 0.4
    target = prediction.clone()
    return prediction, target


def test_wing_loss_zero_when_prediction_matches_target():
    prediction, target = make_pair()
    assert wing_loss(prediction, target, 112).item() == 0.0


def test_wing_loss_is_positive_after_perturbation():
    prediction, target = make_pair()
    value = wing_loss(prediction + 0.1, target, 112).item()
    assert value > 0.0


def test_l1_and_smooth_l1_are_zero_for_equal_inputs():
    prediction, target = make_pair()
    assert l1_loss(prediction, target, 112).item() == 0.0
    assert smooth_l1_loss(prediction, target, 112).item() == 0.0


def test_build_loss_rejects_unknown_names():
    try:
        build_loss("desconocida")
    except ValueError:
        return
    raise AssertionError("build_loss debió rechazar la pérdida")


def test_distillation_loss_reduces_to_weighted_sum_of_zero_terms():
    prediction, target = make_pair()
    embedding = torch.rand(4, 32)
    loss = distillation_loss(
        prediction,
        target,
        target,
        embedding,
        embedding,
        112,
    )
    assert loss.item() == 0.0


def test_loss_scales_with_image_size():
    prediction, target = make_pair()
    small = wing_loss(prediction + 0.2, target, 64).item()
    large = wing_loss(prediction + 0.2, target, 112).item()
    assert large > small
