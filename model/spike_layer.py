import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.amp import custom_bwd, custom_fwd
from torch.autograd import Function


def _bounded_logit(value: float, lower: float = 0.5, upper: float = 1.0, eps: float = 1e-6) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if torch.any((tensor < lower) | (tensor > upper)):
        raise ValueError(f"bounded dynamics init requires {lower} <= value <= {upper}, got {value}.")
    scaled = ((tensor - lower) / (upper - lower)).clamp(eps, 1.0 - eps)
    return torch.logit(scaled)


def _positive_gamma_init(value: float) -> torch.Tensor:
    gamma = 1.0 if value <= 0 else value
    return torch.as_tensor(gamma, dtype=torch.float32)


def _inv_softplus(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(1e-6)
    return value + torch.log(-torch.expm1(-value))


def _sigmoid_gamma_init(value: torch.Tensor, eps: float) -> torch.Tensor:
    if torch.any((value <= 0) | (value >= 1)):
        raise ValueError("learnable sigmoid gamma requires 0 < gamma_init < 1; use --gamma_init 0.5 for the original setting.")
    return torch.logit(value.clamp(eps, 1.0 - eps))


def _unit_interval_logit(value: float, eps: float, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if torch.any((tensor < 0) | (tensor > 1)):
        raise ValueError(f"{name} must be in [0, 1], got {value}.")
    return torch.logit(tensor.clamp(eps, 1.0 - eps))


class SpikeModule(nn.Module):
    def __init__(self):
        super().__init__()
        self._spiking = False

    def set_spike_state(self, use_spike=True):
        self._spiking = use_spike

    def forward(self, x):
        if self._spiking is not True and len(x.shape) == 5:
            x = x.mean([0])
        return x


class ATan(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (mem,) = ctx.saved_tensors
        grad_input = grad_output / (1 + (torch.pi * mem) ** 2)
        return grad_input


def _sum_to_shape(grad: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if shape == torch.Size([]):
        return grad.sum().reshape(shape)
    while grad.dim() > len(shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


class LBQBurstSTE(Function):
    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(ctx, mem, gamma, levels, n, surrogate, gamma_grad_mode, emit_integer, tail_scale):
        tail_scale_is_tensor = torch.is_tensor(tail_scale)
        if tail_scale_is_tensor:
            tail_scale_tensor = tail_scale.to(dtype=mem.dtype, device=mem.device)
        else:
            tail_scale_tensor = torch.as_tensor(float(tail_scale), dtype=mem.dtype, device=mem.device)
        ctx.save_for_backward(mem, gamma, levels, tail_scale_tensor)
        ctx.n = float(n)
        ctx.surrogate = surrogate
        ctx.gamma_grad_mode = gamma_grad_mode
        ctx.emit_integer = emit_integer
        ctx.tail_scale_needs_grad = tail_scale_is_tensor and tail_scale.requires_grad
        return levels if emit_integer else levels * gamma

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        mem, gamma, levels, tail_scale = ctx.saved_tensors
        n = ctx.n
        r = mem / gamma
        grad_tail_scale = None

        if ctx.surrogate in ("relsg_et", "relsg-et", "relsg"):
            lower_tail = torch.exp((r - 1).clamp(max=0))
            upper_tail = torch.exp((-(r - n)).clamp(max=0))
            lower_grad = tail_scale * lower_tail
            upper_grad = tail_scale * upper_tail
            d_level = torch.where(
                r < 1,
                lower_grad,
                torch.where(r <= n, torch.ones_like(r), upper_grad),
            )
            if ctx.tail_scale_needs_grad:
                zero = torch.zeros_like(r)
                d_level_d_tail_scale = torch.where(
                    r < 1,
                    lower_tail - 1,
                    torch.where(r <= n, zero, 1 - upper_tail),
                )
                if ctx.emit_integer:
                    grad_tail_scale_element = grad_output * d_level_d_tail_scale
                else:
                    grad_tail_scale_element = grad_output * gamma * d_level_d_tail_scale
                grad_tail_scale = _sum_to_shape(grad_tail_scale_element, tail_scale.shape)
        elif ctx.surrogate in ("box_et", "box-et", "box"):
            d_level = torch.where((r >= 0) & (r <= n + 1), torch.ones_like(r), torch.zeros_like(r))
        else:
            raise ValueError(f"Unknown LBQ surrogate: {ctx.surrogate}")

        if ctx.emit_integer:
            grad_mem = grad_output * d_level / gamma
        else:
            grad_mem = grad_output * d_level

        if ctx.gamma_grad_mode == "none":
            grad_gamma_element = torch.zeros_like(grad_output)
        elif ctx.gamma_grad_mode == "active":
            active = (r >= 1) & (r <= n)
            if ctx.emit_integer:
                grad_gamma_element = torch.where(active, -r / gamma, torch.zeros_like(r))
            else:
                grad_gamma_element = torch.where(active, levels - r, torch.zeros_like(r))
            grad_gamma_element = grad_output * grad_gamma_element
        elif ctx.gamma_grad_mode == "full":
            if ctx.emit_integer:
                grad_gamma_element = grad_output * (-r * d_level / gamma)
            else:
                grad_gamma_element = grad_output * (levels - r * d_level)
        else:
            raise ValueError(f"Unknown gamma_grad_mode: {ctx.gamma_grad_mode}")

        grad_gamma = _sum_to_shape(grad_gamma_element, gamma.shape)
        return grad_mem, grad_gamma, None, None, None, None, None, grad_tail_scale


class GradScale(Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, scale):
        scale = torch.as_tensor(scale, dtype=input.dtype, device=input.device)
        ctx.save_for_backward(scale)
        return input

    @staticmethod
    def backward(ctx, grad_output):
        (scale,) = ctx.saved_tensors
        return grad_output * scale, None


class CustomActivation(nn.Module):
    """LBQ quantization step and scale-consistent surrogate level B(r)."""

    def __init__(
        self,
        n: int = 20,
        scaling: float = 1.0,
        learnable_scaling: bool = True,
        gamma_param: str = "sigmoid",
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n = int(n)
        self.learnable_scaling = learnable_scaling
        self.gamma_param = gamma_param
        self.eps = eps
        if gamma_param not in ("sigmoid", "softplus"):
            raise ValueError(f"Unknown gamma_param: {gamma_param}")

        gamma_init = _positive_gamma_init(float(scaling))
        if learnable_scaling:
            if gamma_param == "sigmoid":
                self.scaling = nn.Parameter(_sigmoid_gamma_init(gamma_init, eps))
            else:
                self.scaling = nn.Parameter(_inv_softplus(gamma_init - eps))
        else:
            self.register_buffer("scaling", gamma_init)

    @property
    def rho(self) -> torch.Tensor:
        """Paper name for the learnable pre-Softplus step parameter.

        The state_dict key intentionally remains ``scaling`` for backward
        compatibility with existing checkpoints.
        """
        return self.scaling

    def get_gamma(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        if self.learnable_scaling:
            if self.gamma_param == "sigmoid":
                gamma = torch.sigmoid(self.scaling).clamp_min(self.eps)
            else:
                gamma = F.softplus(self.scaling) + self.eps
        else:
            gamma = self.scaling.clamp_min(self.eps)
        if dtype is not None or device is not None:
            gamma = gamma.to(dtype=dtype if dtype is not None else gamma.dtype, device=device)
        return gamma

    def get_s(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        """Legacy alias for older analysis scripts."""
        return self.get_gamma(dtype=dtype, device=device)

    def set_gamma(self, gamma: torch.Tensor | float) -> None:
        gamma = torch.as_tensor(gamma, dtype=self.scaling.dtype, device=self.scaling.device)
        gamma = gamma.detach().clamp_min(self.eps)
        if self.learnable_scaling:
            if self.gamma_param == "sigmoid":
                gamma = gamma.clamp(max=1.0 - self.eps)
                value = _sigmoid_gamma_init(gamma, self.eps)
            else:
                value = _inv_softplus(gamma - self.eps)
            self.scaling.data.copy_(value.to(dtype=self.scaling.dtype, device=self.scaling.device))
        else:
            self.scaling.data.copy_(gamma.to(dtype=self.scaling.dtype, device=self.scaling.device))

    def relsg_et(self, r: torch.Tensor, tail_scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        n = float(self.n)
        if not torch.is_tensor(tail_scale):
            tail_scale = torch.as_tensor(float(tail_scale), dtype=r.dtype, device=r.device)
        else:
            tail_scale = tail_scale.to(dtype=r.dtype, device=r.device)
        lower_tail = torch.exp((r - 1).clamp(max=0))
        upper_tail = torch.exp((-(r - n)).clamp(max=0))
        lower = 1 + tail_scale * (lower_tail - 1)
        upper = n + tail_scale * (1 - upper_tail)
        return torch.where(
            r < 1,
            lower,
            torch.where(r <= n, r, upper),
        )

    def box_et(self, r: torch.Tensor) -> torch.Tensor:
        n = float(self.n)
        return torch.where(
            r < 0,
            torch.zeros_like(r),
            torch.where(r <= n + 1, r, torch.full_like(r, n + 1)),
        )

    def forward(self, mem: torch.Tensor, surrogate: str = "relsg_et", tail_scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        gamma = self.get_gamma(dtype=mem.dtype, device=mem.device)
        r = mem / gamma
        if surrogate in ("relsg_et", "relsg-et", "relsg"):
            level = self.relsg_et(r, tail_scale)
        elif surrogate in ("box_et", "box-et", "box"):
            level = self.box_et(r)
        else:
            raise ValueError(f"Unknown LBQ surrogate: {surrogate}")
        return gamma * level


class LIFAct(nn.Module):
    """LIF neuron with LBQ burst quantization.

    During training, bursting output follows Eq. (9) in LBQ:
    S_fwd = gamma * (B(U / gamma) + stop_grad(S - B(U / gamma))).
    The bursting reset follows the paper's spike-triggered gate: any nonzero
    burst level triggers the same soft reset, regardless of burst magnitude.
    """

    def __init__(
        self,
        spiking_condition: str = "Bursting",
        n_levels: int = 20,
        trainable: bool = True,
        trainable_dynamics: bool = False,
        beta: float = 0.5,
        beta_spike: float = 0.5,
        scaling: float = 1.0,
        limiting_resting: bool = False,
        surrogate: str = "relsg_et",
        gamma_grad_mode: str = "full",
        tail_scale: float = 1.0,
        trainable_tail_scale: bool = False,
        gamma_param: str = "sigmoid",
        gamma_eps: float = 1e-6,
        gamma_init_mode: str = "manual",
        gamma_grad_scale: str = "none",
        emit_integer: bool = False,
        burst_rounding: str = "floor",
        gamma_init: float | None = None,
        burst_reset_mode: str = "subtractive",
    ):
        super().__init__()
        assert spiking_condition in ("Binary", "Bursting", "Ternary")
        if burst_rounding not in ("floor", "round"):
            raise ValueError(f"Unknown burst_rounding: {burst_rounding}")
        if gamma_init_mode not in ("manual", "lsq_first_batch"):
            raise ValueError(f"Unknown gamma_init_mode: {gamma_init_mode}")
        if gamma_grad_scale not in ("none", "lsq"):
            raise ValueError(f"Unknown gamma_grad_scale: {gamma_grad_scale}")
        if burst_reset_mode not in ("subtractive", "legacy_multiplicative"):
            raise ValueError(f"Unknown burst_reset_mode: {burst_reset_mode}")
        self.spiking_condition = spiking_condition
        self.n = int(n_levels)
        self.limiting_resting = limiting_resting
        self.surrogate = surrogate
        self.gamma_grad_mode = gamma_grad_mode
        self.burst_rounding = burst_rounding
        self.burst_reset_mode = burst_reset_mode
        self.gamma_init_mode = gamma_init_mode
        self.gamma_grad_scale = gamma_grad_scale
        self.gamma_eps = gamma_eps
        self._gamma_lsq_initialized = gamma_init_mode == "manual"
        if not 0.0 <= tail_scale <= 1.0:
            raise ValueError(f"tail_scale must be in [0, 1], got {tail_scale}.")
        self.trainable_tail_scale = trainable_tail_scale
        if trainable_tail_scale:
            self.tail_scale_param = nn.Parameter(_unit_interval_logit(tail_scale, gamma_eps, "tail_scale"))
        else:
            self.tail_scale = float(tail_scale)
        self.gamma_param = gamma_param
        self.emit_integer = emit_integer
        self.spike_func = ATan.apply
        self.relu = nn.ReLU()

        if trainable_dynamics:
            beta_init = _bounded_logit(beta)
            spike_init = _bounded_logit(beta_spike)
            self.beta_param = nn.Parameter(beta_init)
            self.spike_param = nn.Parameter(spike_init)
        else:
            self.register_buffer("beta_param", torch.as_tensor(beta, dtype=torch.float32))
            self.register_buffer("spike_param", torch.as_tensor(beta_spike, dtype=torch.float32))

        gamma_value = scaling if gamma_init is None else gamma_init
        gamma_init = _positive_gamma_init(gamma_value)
        arange_n = torch.arange(1, self.n, dtype=torch.float32)
        self.register_buffer("arange_n", arange_n)
        self.register_buffer("start_levels", arange_n * gamma_init)
        self.register_buffer("end_levels", (arange_n + 1) * gamma_init)
        self.act = CustomActivation(
            n=self.n,
            scaling=float(gamma_init.item()),
            learnable_scaling=trainable,
            gamma_param=gamma_param,
            eps=gamma_eps,
        )

    def _refresh_level_buffers(self, gamma: torch.Tensor) -> None:
        gamma = gamma.detach().to(dtype=self.start_levels.dtype, device=self.start_levels.device)
        self.start_levels.copy_(self.arange_n * gamma)
        self.end_levels.copy_((self.arange_n + 1) * gamma)

    def _sync_gamma_after_init(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.broadcast(self.act.scaling.data, src=0)
        gamma = self.act.get_gamma(dtype=self.start_levels.dtype, device=self.start_levels.device)
        self._refresh_level_buffers(gamma)

    def _maybe_lsq_init_gamma(self, x_seq: torch.Tensor, beta: torch.Tensor) -> None:
        if self.spiking_condition != "Bursting" or self._gamma_lsq_initialized:
            return
        with torch.no_grad():
            mem = torch.zeros_like(x_seq[0])
            total_abs = torch.zeros((), dtype=torch.float32, device=x_seq.device)
            count = 0
            for t in range(x_seq.shape[0]):
                mem = beta * mem + x_seq[t]
                total_abs = total_abs + mem.detach().abs().float().sum()
                count += mem.numel()
            mean_abs = total_abs / max(1, count)
            gamma = (2.0 * mean_abs / math.sqrt(float(self.n))).clamp_min(self.gamma_eps)
            self.act.set_gamma(gamma)
            self._refresh_level_buffers(self.act.get_gamma(dtype=self.start_levels.dtype, device=self.start_levels.device))
            self._sync_gamma_after_init()
            self._gamma_lsq_initialized = True

    def _scale_gamma_gradient(self, gamma: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        if not gamma.requires_grad:
            return gamma
        if self.gamma_grad_scale != "lsq":
            return gamma
        scale = 1.0 / math.sqrt(max(1, x_seq.numel()) * float(self.n))
        return GradScale.apply(gamma, scale)

    def _beta(self, dtype: torch.dtype, device) -> torch.Tensor:
        if isinstance(self.beta_param, nn.Parameter):
            beta = 0.5 + 0.5 * torch.sigmoid(self.beta_param)
        else:
            beta = self.beta_param
        return beta.to(dtype=dtype, device=device)

    def _beta_spike(self, dtype: torch.dtype, device) -> torch.Tensor:
        if isinstance(self.spike_param, nn.Parameter):
            beta_spike = 0.5 + 0.5 * torch.sigmoid(self.spike_param)
        else:
            beta_spike = self.spike_param
        return beta_spike.to(dtype=dtype, device=device)

    def get_tail_scale(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        if self.trainable_tail_scale:
            tail_scale = torch.sigmoid(self.tail_scale_param)
        else:
            tail_scale = torch.as_tensor(self.tail_scale, dtype=torch.float32)
        if dtype is not None or device is not None:
            tail_scale = tail_scale.to(dtype=dtype if dtype is not None else tail_scale.dtype, device=device)
        return tail_scale

    def _get_spike_levels(self, mem: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        r = mem / gamma
        if self.burst_rounding == "round":
            levels = torch.round(r)
        else:
            levels = torch.floor(r)
        return levels.clamp(0, self.n)

    def forward(self, input_seq: torch.Tensor) -> torch.Tensor:
        x_seq = self.relu(input_seq) if self.limiting_resting else input_seq
        # Learnable ternary thresholds create reductions over large activation
        # maps.  Keeping that surrogate path in fp16 can overflow before
        # GradScaler gets a chance to unscale it, eventually driving the AMP
        # scale to zero.  The hard {-1, 0, 1} forward values are unchanged;
        # only the differentiable surrogate arithmetic is promoted to fp32.
        if self.spiking_condition == "Ternary" and x_seq.is_cuda:
            x_seq = x_seq.float()
        dtype = x_seq.dtype
        device = x_seq.device

        beta = self._beta(dtype, device)
        beta_spike = self._beta_spike(dtype, device)
        self._maybe_lsq_init_gamma(x_seq, beta)
        gamma = self.act.get_gamma(dtype=dtype, device=device)
        gamma = self._scale_gamma_gradient(gamma, x_seq)
        tail_scale = self.get_tail_scale(dtype=dtype, device=device) if self.trainable_tail_scale else self.tail_scale

        mem = torch.zeros_like(x_seq[0], device=device)
        out = torch.zeros_like(x_seq, device=device)

        for t in range(x_seq.shape[0]):
            mem = beta * mem + x_seq[t]

            if self.spiking_condition == "Ternary":
                # The ternary state space remains {-1, 0, 1}.  ``gamma`` is the
                # (optionally learnable) symmetric threshold scale; gamma=1
                # reproduces the historical +/-0.5 thresholds.  The forward is
                # hard, while Box-ET/ReLSG-ET only select the backward path.
                r = mem / gamma
                hard = torch.sign(r)
                hard = torch.where(r.abs() < 0.5, torch.zeros_like(hard), hard)
                if self.surrogate in ("relsg_et", "relsg-et", "relsg"):
                    abs_r = r.abs()
                    relsg_mag = torch.where(
                        abs_r <= 1,
                        abs_r,
                        1 + tail_scale * (1 - torch.exp(-(abs_r - 1))),
                    )
                    surrogate_value = r.sign() * relsg_mag
                else:
                    surrogate_value = r.clamp(-1, 1)
                spk = surrogate_value + (hard - surrogate_value).detach()
                reset_gate = hard.abs() > 0
                out[t] = spk
                mem = mem * (1 - beta_spike * reset_gate.to(dtype))

            elif self.spiking_condition == "Binary":
                # A learnable Binary configuration learns its positive firing
                # threshold through gamma but still emits exactly {0, 1}.
                hard = (mem > gamma).to(dtype)
                spk = self.spike_func(mem - gamma)
                reset_gate = hard > 0
                out[t] = spk
                mem = mem * (1 - beta_spike * reset_gate.to(dtype))

            else:
                levels = self._get_spike_levels(mem, gamma)
                levels = levels.detach()
                out[t] = LBQBurstSTE.apply(
                    mem,
                    gamma,
                    levels,
                    self.n,
                    self.surrogate,
                    self.gamma_grad_mode,
                    self.emit_integer,
                    tail_scale,
                )
                reset_gate = levels > 0
                if self.burst_reset_mode == "legacy_multiplicative":
                    # Compatibility mode for the already completed Table-6
                    # Binary/Nmax=5 experiment family. New paper-aligned runs
                    # retain the default subtractive reset.
                    mem = mem * (1 - beta_spike * reset_gate.to(dtype))
                else:
                    mem = mem - beta_spike * gamma * reset_gate.to(dtype)

        return out


class SpikeConv(SpikeModule):
    def __init__(self, conv, step=2):
        super().__init__()
        self.conv = conv
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.conv(x)
        return torch.stack([self.conv(x[i]) for i in range(self.step)])


class SpikePool(SpikeModule):
    def __init__(self, pool, step=2):
        super().__init__()
        self.pool = pool
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.pool(x)
        t, b = x.shape[:2]
        out = self.pool(x.flatten(0, 1))
        return out.view(t, b, *out.shape[1:]).contiguous()


class myBatchNorm3d(SpikeModule):
    def __init__(self, BN: nn.BatchNorm2d, step=2):
        super().__init__()
        self.bn = nn.BatchNorm3d(
            BN.num_features,
            eps=BN.eps,
            momentum=BN.momentum,
            affine=BN.affine,
            track_running_stats=BN.track_running_stats,
        )
        self.step = step
        if BN.affine:
            self.bn.weight.data.copy_(BN.weight.data)
            self.bn.bias.data.copy_(BN.bias.data)
        if BN.track_running_stats:
            self.bn.running_mean.data.copy_(BN.running_mean.data)
            self.bn.running_var.data.copy_(BN.running_var.data)

    def forward(self, x):
        if self._spiking is not True:
            return self.bn(x.unsqueeze(2)).squeeze(2)
        out = x.permute(1, 2, 0, 3, 4)
        out = self.bn(out)
        return out.permute(2, 0, 1, 3, 4).contiguous()


class tdBatchNorm2d(nn.BatchNorm2d, SpikeModule):
    """Time-dependent batch norm for spike tensors shaped [T, B, C, H, W]."""

    def __init__(self, bn: nn.BatchNorm2d, alpha: float):
        super().__init__(bn.num_features, bn.eps, bn.momentum, bn.affine, bn.track_running_stats)
        self.alpha = alpha
        self.V_th = 0.5
        if bn.affine:
            self.weight.data.copy_(bn.weight.data)
            self.bias.data.copy_(bn.bias.data)
        if bn.track_running_stats:
            self.running_mean.data.copy_(bn.running_mean.data)
            self.running_var.data.copy_(bn.running_var.data)

    def forward(self, input):
        if self._spiking is not True:
            self.training = False
            return super().forward(input)

        exponential_average_factor = 0.0
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked += 1
                if self.momentum is None:
                    exponential_average_factor = 1.0 / float(self.num_batches_tracked)
                else:
                    exponential_average_factor = self.momentum

        if self.training:
            mean = input.mean([0, 1, 3, 4])
            var = input.var([0, 1, 3, 4], unbiased=False)
            n = input.numel() / input.size(2)
            with torch.no_grad():
                self.running_mean = exponential_average_factor * mean + (1 - exponential_average_factor) * self.running_mean
                self.running_var = exponential_average_factor * var * n / (n - 1) + (1 - exponential_average_factor) * self.running_var
        else:
            mean = self.running_mean
            var = self.running_var

        channel_dim = input.shape[2]
        input = self.alpha * self.V_th * (input - mean.reshape(1, 1, channel_dim, 1, 1)) / (
            torch.sqrt(var.reshape(1, 1, channel_dim, 1, 1) + self.eps)
        )
        if self.affine:
            input = input * self.weight.reshape(1, 1, channel_dim, 1, 1) + self.bias.reshape(1, 1, channel_dim, 1, 1)
        return input
