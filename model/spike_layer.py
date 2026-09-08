"""Spiking operators for the released LBQ training protocol."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import custom_bwd, custom_fwd
from torch.autograd import Function


def _positive_gamma_init(value: float) -> torch.Tensor:
    gamma = 1.0 if value <= 0 else value
    return torch.as_tensor(gamma, dtype=torch.float32)


def _inv_softplus(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp_min(1e-6)
    return value + torch.log(-torch.expm1(-value))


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
    """LBQ forward quantization with the paper's ReLSG-ET backward path."""

    @staticmethod
    @custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(ctx, mem, gamma, levels, n, tail_scale):
        tail_scale = tail_scale.to(dtype=mem.dtype, device=mem.device)
        ctx.save_for_backward(mem, gamma, levels, tail_scale)
        ctx.n = float(n)
        return levels * gamma

    @staticmethod
    @custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        mem, gamma, levels, tail_scale = ctx.saved_tensors
        r = mem / gamma
        lower_tail = torch.exp((r - 1).clamp(max=0))
        upper_tail = torch.exp((-(r - ctx.n)).clamp(max=0))
        d_level = torch.where(
            r < 1,
            tail_scale * lower_tail,
            torch.where(r <= ctx.n, torch.ones_like(r), tail_scale * upper_tail),
        )

        grad_mem = grad_output * d_level
        grad_gamma = _sum_to_shape(grad_output * (levels - r * d_level), gamma.shape)

        zero = torch.zeros_like(r)
        d_level_d_tail_scale = torch.where(
            r < 1,
            lower_tail - 1,
            torch.where(r <= ctx.n, zero, 1 - upper_tail),
        )
        grad_tail_scale = _sum_to_shape(
            grad_output * gamma * d_level_d_tail_scale,
            tail_scale.shape,
        )
        return grad_mem, grad_gamma, None, None, grad_tail_scale


class CustomActivation(nn.Module):
    """Positive learnable LBQ step and ReLSG-ET surrogate level."""

    def __init__(self, n: int = 20, scaling: float = 1.0, eps: float = 1e-6):
        super().__init__()
        self.n = int(n)
        self.eps = eps
        gamma_init = _positive_gamma_init(float(scaling))
        # Keep the historical state_dict key for released checkpoint compatibility.
        self.scaling = nn.Parameter(_inv_softplus(gamma_init - eps))

    @property
    def rho(self) -> torch.Tensor:
        """Paper name for the learnable pre-Softplus step parameter."""
        return self.scaling

    def get_gamma(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        gamma = F.softplus(self.scaling) + self.eps
        if dtype is not None or device is not None:
            gamma = gamma.to(dtype=dtype if dtype is not None else gamma.dtype, device=device)
        return gamma

    def set_gamma(self, gamma: torch.Tensor | float) -> None:
        gamma = torch.as_tensor(gamma, dtype=self.scaling.dtype, device=self.scaling.device)
        value = _inv_softplus(gamma.detach().clamp_min(self.eps) - self.eps)
        self.scaling.data.copy_(value)

    def relsg_et(self, r: torch.Tensor, tail_scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        if not torch.is_tensor(tail_scale):
            tail_scale = torch.as_tensor(float(tail_scale), dtype=r.dtype, device=r.device)
        else:
            tail_scale = tail_scale.to(dtype=r.dtype, device=r.device)
        lower_tail = torch.exp((r - 1).clamp(max=0))
        upper_tail = torch.exp((-(r - float(self.n))).clamp(max=0))
        lower = 1 + tail_scale * (lower_tail - 1)
        upper = self.n + tail_scale * (1 - upper_tail)
        return torch.where(r < 1, lower, torch.where(r <= self.n, r, upper))

    def forward(self, mem: torch.Tensor, tail_scale: torch.Tensor | float = 1.0) -> torch.Tensor:
        gamma = self.get_gamma(dtype=mem.dtype, device=mem.device)
        return gamma * self.relsg_et(mem / gamma, tail_scale)


class LIFAct(nn.Module):
    """LIF neuron implementing the released LBQ + ReLSG-ET formulation."""

    def __init__(
        self,
        n_levels: int = 5,
        beta: float = 0.85,
        beta_spike: float = 0.85,
        gamma_init: float = 0.5,
        tail_scale: float = 0.5,
        gamma_eps: float = 1e-6,
    ):
        super().__init__()
        if not 0.0 <= tail_scale <= 1.0:
            raise ValueError(f"tail_scale must be in [0, 1], got {tail_scale}.")
        self.n = int(n_levels)
        self.register_buffer("beta_param", torch.as_tensor(beta, dtype=torch.float32))
        self.register_buffer("spike_param", torch.as_tensor(beta_spike, dtype=torch.float32))
        self.tail_scale_param = nn.Parameter(
            _unit_interval_logit(tail_scale, gamma_eps, "tail_scale")
        )
        self.act = CustomActivation(n=self.n, scaling=gamma_init, eps=gamma_eps)

    def get_tail_scale(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        tail_scale = torch.sigmoid(self.tail_scale_param)
        if dtype is not None or device is not None:
            tail_scale = tail_scale.to(
                dtype=dtype if dtype is not None else tail_scale.dtype,
                device=device,
            )
        return tail_scale

    def forward(self, input_seq: torch.Tensor) -> torch.Tensor:
        dtype = input_seq.dtype
        device = input_seq.device
        beta = self.beta_param.to(dtype=dtype, device=device)
        beta_spike = self.spike_param.to(dtype=dtype, device=device)
        gamma = self.act.get_gamma(dtype=dtype, device=device)
        tail_scale = self.get_tail_scale(dtype=dtype, device=device)

        mem = torch.zeros_like(input_seq[0], device=device)
        out = torch.zeros_like(input_seq, device=device)
        for t in range(input_seq.shape[0]):
            mem = beta * mem + input_seq[t]
            levels = torch.floor(mem / gamma).clamp(0, self.n).detach()
            out[t] = LBQBurstSTE.apply(mem, gamma, levels, self.n, tail_scale)
            reset_gate = levels > 0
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
