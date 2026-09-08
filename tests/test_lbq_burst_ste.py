import torch

from model.spike_layer import CustomActivation, LBQBurstSTE, LIFAct


def _burst_ste_grad_mem(mem_values, *, gamma_value=1.0, n=4, surrogate="box_et"):
    mem = torch.tensor(mem_values, dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(gamma_value, dtype=torch.float64, requires_grad=True)
    levels = torch.div(mem, gamma.detach(), rounding_mode="floor").clamp(0, n).detach()

    out = LBQBurstSTE.apply(mem, gamma, levels, n, surrogate, "full", False, 1.0)
    out.sum().backward()
    return levels.detach(), mem.grad.detach(), gamma.grad.detach()


def test_box_et_uses_legacy_clamp_ste_gradient_window():
    levels, grad_mem, _ = _burst_ste_grad_mem(
        [-0.1, 0.0, 0.5, 1.0, 4.0, 4.5, 5.0, 5.1],
        gamma_value=1.0,
        n=4,
    )

    assert torch.equal(levels, torch.tensor([0, 0, 0, 1, 4, 4, 4, 4], dtype=torch.float64))
    assert torch.equal(grad_mem, torch.tensor([0, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float64))


def test_box_et_subthreshold_gradients_are_present_for_small_gamma():
    _, grad_mem, _ = _burst_ste_grad_mem(
        [-0.01, 0.0, 0.02, 0.09, 0.10, 0.45, 0.50, 0.51],
        gamma_value=0.1,
        n=4,
    )

    assert torch.equal(grad_mem, torch.tensor([0, 1, 1, 1, 1, 1, 1, 0], dtype=torch.float64))


def test_gamma_grad_mode_none_blocks_gamma_gradient():
    mem = torch.tensor([0.2, 1.2, 4.8], dtype=torch.float64, requires_grad=True)
    gamma = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    levels = torch.div(mem, gamma.detach(), rounding_mode="floor").clamp(0, 4).detach()

    out = LBQBurstSTE.apply(mem, gamma, levels, 4, "box_et", "none", False, 1.0)
    out.sum().backward()

    assert gamma.grad.item() == 0.0


def test_custom_activation_relsg_tail_scale_matches_tail_derivatives():
    act = CustomActivation(n=4, scaling=1.0, learnable_scaling=False)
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


def test_custom_activation_ste_matches_full_lbq_burst_ste():
    mem_values = [-0.2, 0.5, 1.2, 3.7, 4.6, 5.2]
    act = CustomActivation(n=4, scaling=1.0, learnable_scaling=False)

    mem_custom = torch.tensor(mem_values, dtype=torch.float64, requires_grad=True)
    gamma_custom = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tail_custom = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    levels_custom = torch.div(mem_custom, gamma_custom.detach(), rounding_mode="floor").clamp(0, 4).detach()
    bp = act.relsg_et(mem_custom / gamma_custom, tail_custom)
    out_custom = (bp - bp.detach() + levels_custom) * gamma_custom
    out_custom.sum().backward()

    mem_ste = torch.tensor(mem_values, dtype=torch.float64, requires_grad=True)
    gamma_ste = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    tail_ste = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)
    levels_ste = torch.div(mem_ste, gamma_ste.detach(), rounding_mode="floor").clamp(0, 4).detach()
    out_ste = LBQBurstSTE.apply(mem_ste, gamma_ste, levels_ste, 4, "relsg_et", "full", False, tail_ste)
    out_ste.sum().backward()

    assert torch.equal(out_custom.detach(), out_ste.detach())
    assert torch.allclose(mem_custom.grad, mem_ste.grad)
    assert torch.allclose(gamma_custom.grad, gamma_ste.grad)
    assert torch.allclose(tail_custom.grad, tail_ste.grad)


def test_bursting_lif_uses_one_subtractive_reset_for_any_nonzero_burst_level():
    lif = LIFAct(
        spiking_condition="Bursting",
        n_levels=5,
        trainable=False,
        trainable_dynamics=False,
        beta=1.0,
        beta_spike=0.75,
        gamma_init=2.0,
        surrogate="box_et",
    )

    # Eq. (8): U <- U_tilde - alpha * gamma * I(S > 0).
    # The three batch items emit one burst, three bursts, and no burst at t=0.
    # Both firing items must subtract exactly one alpha*gamma (=1.5), while the
    # non-firing item must preserve its membrane potential unchanged.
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


def test_bursting_lif_legacy_multiplicative_reset_is_available_for_reproduction():
    lif = LIFAct(
        spiking_condition="Bursting",
        n_levels=5,
        trainable=False,
        trainable_dynamics=False,
        beta=1.0,
        beta_spike=0.75,
        gamma_init=2.0,
        surrogate="box_et",
        burst_reset_mode="legacy_multiplicative",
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
                [[0.0], [0.0], [2.0]],
            ]
        ),
    )


def test_bursting_lif_can_round_burst_levels():
    lif = LIFAct(
        spiking_condition="Bursting",
        n_levels=4,
        trainable=False,
        trainable_dynamics=False,
        beta=1.0,
        beta_spike=1.0,
        gamma_init=1.0,
        surrogate="box_et",
        burst_rounding="round",
    )

    input_seq = torch.tensor([[[0.6]]], dtype=torch.float32)

    out = lif(input_seq)

    assert torch.equal(out, torch.tensor([[[1.0]]]))


def test_lsq_gamma_grad_scale_scales_learnable_gamma_gradient():
    def scaling_grad(gamma_grad_scale):
        lif = LIFAct(
            spiking_condition="Bursting",
            n_levels=4,
            trainable=True,
            trainable_dynamics=False,
            beta=1.0,
            gamma_init=1.0,
            gamma_param="softplus",
            surrogate="box_et",
            burst_rounding="round",
            gamma_grad_scale=gamma_grad_scale,
        )
        input_seq = torch.tensor([[[0.6]]], dtype=torch.float32)
        lif(input_seq).sum().backward()
        return lif.act.scaling.grad.detach()

    unscaled = scaling_grad("none")
    scaled = scaling_grad("lsq")

    assert torch.allclose(scaled, unscaled * 0.5)


def test_lsq_first_batch_initializes_gamma_once_from_membrane_mean():
    lif = LIFAct(
        spiking_condition="Bursting",
        n_levels=4,
        trainable=True,
        trainable_dynamics=False,
        beta=1.0,
        gamma_init=0.5,
        gamma_param="softplus",
        surrogate="box_et",
        gamma_init_mode="lsq_first_batch",
    )

    lif(torch.tensor([[[1.0]], [[3.0]]], dtype=torch.float32))
    first_gamma = lif.act.get_gamma(dtype=torch.float32).detach()

    lif(torch.tensor([[[10.0]]], dtype=torch.float32))
    second_gamma = lif.act.get_gamma(dtype=torch.float32).detach()

    assert torch.allclose(first_gamma, torch.tensor(2.5), atol=1e-5)
    assert torch.allclose(second_gamma, first_gamma)
