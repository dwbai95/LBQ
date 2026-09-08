import torch

from model.spike_layer import CustomActivation, LBQBurstSTE, LIFAct


def test_relsg_tail_scale_matches_tail_derivatives():
    act = CustomActivation(n=4, scaling=1.0)
    r = torch.tensor([0.5, 2.0, 5.0], dtype=torch.float64, requires_grad=True)
    tail_scale = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)

    level = act.relsg_et(r, tail_scale)
    level.sum().backward()

    expected_r_grad = torch.tensor(
        [
            0.25 * torch.exp(torch.tensor(-0.5, dtype=torch.float64)),
            1.0,
            0.25 * torch.exp(torch.tensor(-1.0, dtype=torch.float64)),
        ],
        dtype=torch.float64,
    )
    expected_tail_grad = (
        torch.exp(torch.tensor(-0.5, dtype=torch.float64)) - 1
        + 1
        - torch.exp(torch.tensor(-1.0, dtype=torch.float64))
    )

    assert torch.allclose(r.grad, expected_r_grad)
    assert torch.allclose(tail_scale.grad, expected_tail_grad)


def test_custom_activation_matches_lbq_burst_ste_gradients():
    mem_values = [-0.2, 0.5, 1.2, 3.7, 4.6, 5.2]
    act = CustomActivation(n=4, scaling=1.0)

    mem_custom = torch.tensor(mem_values, dtype=torch.float64, requires_grad=True)
    gamma_custom = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tail_custom = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    levels_custom = torch.floor(mem_custom / gamma_custom.detach()).clamp(0, 4).detach()
    bp = act.relsg_et(mem_custom / gamma_custom, tail_custom)
    out_custom = (bp - bp.detach() + levels_custom) * gamma_custom
    out_custom.sum().backward()

    mem_ste = torch.tensor(mem_values, dtype=torch.float64, requires_grad=True)
    gamma_ste = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tail_ste = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    levels_ste = torch.floor(mem_ste / gamma_ste.detach()).clamp(0, 4).detach()
    out_ste = LBQBurstSTE.apply(mem_ste, gamma_ste, levels_ste, 4, tail_ste)
    out_ste.sum().backward()

    assert torch.equal(out_custom.detach(), out_ste.detach())
    assert torch.allclose(mem_custom.grad, mem_ste.grad)
    assert torch.allclose(gamma_custom.grad, gamma_ste.grad)
    assert torch.allclose(tail_custom.grad, tail_ste.grad)


def test_lbq_uses_one_subtractive_reset_for_any_nonzero_burst_level():
    lif = LIFAct(
        n_levels=5,
        beta=1.0,
        beta_spike=0.75,
        gamma_init=2.0,
        tail_scale=0.5,
    )
    input_seq = torch.tensor(
        [
            [[2.4], [6.4], [1.8]],
            [[1.2], [0.0], [0.3]],
        ],
        dtype=torch.float32,
    )

    out = lif(input_seq)

    assert torch.equal(
        out,
        torch.tensor(
            [
                [[2.0], [6.0], [0.0]],
                [[2.0], [4.0], [2.0]],
            ]
        ),
    )


def test_lbq_learns_gamma_and_relsg_tail_scale():
    lif = LIFAct(n_levels=5, gamma_init=0.75, tail_scale=0.5)
    inputs = torch.tensor(
        [[[0.4, 0.9, 1.4]], [[0.2, -0.8, 0.7]]],
        requires_grad=True,
    )

    lif(inputs).square().sum().backward()

    assert lif.act.scaling.grad is not None
    assert lif.tail_scale_param.grad is not None
