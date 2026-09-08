import torch

from model.spike_layer import LIFAct


def _gamma_grad(condition: str, surrogate: str = "box_et") -> torch.Tensor:
    layer = LIFAct(
        spiking_condition=condition,
        n_levels=5,
        trainable=True,
        trainable_dynamics=False,
        beta=0.85,
        beta_spike=0.85,
        gamma_init=0.75,
        gamma_param="softplus",
        surrogate=surrogate,
        tail_scale=0.5,
        trainable_tail_scale=False,
    )
    x = torch.tensor([[[0.4, 0.9, 1.4]], [[0.2, -0.8, 0.7]]], requires_grad=True)
    y = layer(x)
    y.square().sum().backward()
    return layer.act.scaling.grad


def test_binary_learnable_threshold_gets_gradient_and_stays_binary():
    layer = LIFAct(
        spiking_condition="Binary", trainable=True, trainable_dynamics=False,
        gamma_init=0.75, gamma_param="softplus",
    )
    output = layer(torch.tensor([[[0.4, 0.9, 1.4]]]))
    assert set(output.detach().flatten().tolist()) <= {0.0, 1.0}
    assert _gamma_grad("Binary") is not None


def test_ternary_learnable_threshold_gets_gradient_and_stays_ternary():
    layer = LIFAct(
        spiking_condition="Ternary", trainable=True, trainable_dynamics=False,
        gamma_init=0.75, gamma_param="softplus", surrogate="relsg_et",
    )
    output = layer(torch.tensor([[[0.4, -0.9, 1.4]]]))
    assert set(output.detach().flatten().tolist()) <= {-1.0, 0.0, 1.0}
    assert _gamma_grad("Ternary", "relsg_et") is not None
