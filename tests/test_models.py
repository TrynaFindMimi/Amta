import torch

from amta.models import LandmarkModel
from amta.train import count_parameters


def test_mobilenet_small_output_shapes():
    model = LandmarkModel("mobilenet_v3_small", points=98, pretrained=False)
    output, embedding = model(torch.zeros(2, 3, 64, 64))
    assert output.shape == (2, 196)
    assert embedding.shape == (2, model.embedding_dim)


def test_mobilenet_large_output_shapes():
    model = LandmarkModel("mobilenet_v3_large", points=98, pretrained=False)
    output, embedding = model(torch.zeros(1, 3, 64, 64))
    assert output.shape == (1, 196)
    assert embedding.shape == (1, model.embedding_dim)


def test_parameter_count_matches_expected_scale():
    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    parameters = count_parameters(model)
    assert 500_000 < parameters < 3_000_000


def test_unknown_backbone_raises():
    try:
        LandmarkModel("inexistente", pretrained=False)
    except ValueError:
        return
    raise AssertionError("El backbone inválido debió fallar")


def test_gradients_flow_through_head():
    model = LandmarkModel("mobilenet_v3_small", pretrained=False)
    output, _ = model(torch.rand(1, 3, 64, 64))
    output.mean().backward()
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()
