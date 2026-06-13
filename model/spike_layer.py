import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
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


def _unit_interval_logit(value: float, eps: float, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if torch.any((tensor < 0) | (tensor > 1)):
        raise ValueError(f"{name} must be in [0, 1], got {value}.")
    return torch.logit(tensor.clamp(eps, 1.0 - eps))


def _sum_to_shape(grad: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if shape == torch.Size([]):
        return grad.sum().reshape(shape)
    while grad.dim() > len(shape):
        grad = grad.sum(dim=0)
    for dim, size in enumerate(shape):
        if size == 1 and grad.shape[dim] != 1:
            grad = grad.sum(dim=dim, keepdim=True)
    return grad


class SpikingModule(nn.Module):
    def __init__(self):
        super().__init__()
        self._spiking = False

    def set_spike_state(self, use_spike=True):
        self._spiking = use_spike

    def forward(self, x):
        if self._spiking is not True and len(x.shape) == 5:
            x = x.mean([0])
        return x


class BinaryATanSpike(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return (input > 0).to(input.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (mem,) = ctx.saved_tensors
        return grad_output / (1 + (torch.pi * mem) ** 2)


class LBQStraightThroughEstimator(Function):
    @staticmethod
    def forward(ctx, mem, gamma, levels, n_max, surrogate, gamma_grad_mode, emit_integer_levels, lambda_tail):
        lambda_tail_is_tensor = torch.is_tensor(lambda_tail)
        if lambda_tail_is_tensor:
            lambda_tail_tensor = lambda_tail.to(dtype=mem.dtype, device=mem.device)
        else:
            lambda_tail_tensor = torch.as_tensor(float(lambda_tail), dtype=mem.dtype, device=mem.device)
        ctx.save_for_backward(mem, gamma, levels, lambda_tail_tensor)
        ctx.n_max = float(n_max)
        ctx.surrogate = surrogate
        ctx.gamma_grad_mode = gamma_grad_mode
        ctx.emit_integer_levels = emit_integer_levels
        ctx.lambda_tail_needs_grad = lambda_tail_is_tensor and lambda_tail.requires_grad
        return levels if emit_integer_levels else levels * gamma

    @staticmethod
    def backward(ctx, grad_output):
        mem, gamma, levels, lambda_tail = ctx.saved_tensors
        n_max = ctx.n_max
        r = mem / gamma
        grad_lambda_tail = None

        if ctx.surrogate in ("relsg_et", "relsg-et", "relsg"):
            lower_tail = torch.exp((r - 1).clamp(max=0))
            upper_tail = torch.exp((-(r - n_max)).clamp(max=0))
            lower_grad = lambda_tail * lower_tail
            upper_grad = lambda_tail * upper_tail
            d_level = torch.where(
                r < 1,
                lower_grad,
                torch.where(r <= n_max, torch.ones_like(r), upper_grad),
            )
            if ctx.lambda_tail_needs_grad:
                zero = torch.zeros_like(r)
                d_level_d_lambda_tail = torch.where(
                    r < 1,
                    lower_tail - 1,
                    torch.where(r <= n_max, zero, 1 - upper_tail),
                )
                if ctx.emit_integer_levels:
                    grad_lambda_tail_element = grad_output * d_level_d_lambda_tail
                else:
                    grad_lambda_tail_element = grad_output * gamma * d_level_d_lambda_tail
                grad_lambda_tail = _sum_to_shape(grad_lambda_tail_element, lambda_tail.shape)
        elif ctx.surrogate in ("box_et", "box-et", "box"):
            d_level = torch.where((r >= 0) & (r <= n_max + 1), torch.ones_like(r), torch.zeros_like(r))
        else:
            raise ValueError(f"Unknown LBQ surrogate: {ctx.surrogate}")

        grad_mem = grad_output * d_level / gamma if ctx.emit_integer_levels else grad_output * d_level

        if ctx.gamma_grad_mode == "none":
            grad_gamma_element = torch.zeros_like(grad_output)
        elif ctx.gamma_grad_mode == "active":
            active = (r >= 1) & (r <= n_max)
            if ctx.emit_integer_levels:
                grad_gamma_element = torch.where(active, -r / gamma, torch.zeros_like(r))
            else:
                grad_gamma_element = torch.where(active, levels - r, torch.zeros_like(r))
            grad_gamma_element = grad_output * grad_gamma_element
        elif ctx.gamma_grad_mode == "full":
            if ctx.emit_integer_levels:
                grad_gamma_element = grad_output * (-r * d_level / gamma)
            else:
                grad_gamma_element = grad_output * (levels - r * d_level)
        else:
            raise ValueError(f"Unknown gamma_grad_mode: {ctx.gamma_grad_mode}")

        grad_gamma = _sum_to_shape(grad_gamma_element, gamma.shape)
        return grad_mem, grad_gamma, None, None, None, None, None, grad_lambda_tail


class GradientScale(Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, scale):
        scale = torch.as_tensor(scale, dtype=input.dtype, device=input.device)
        ctx.save_for_backward(scale)
        return input

    @staticmethod
    def backward(ctx, grad_output):
        (scale,) = ctx.saved_tensors
        return grad_output * scale, None


class LBQQuantizer(nn.Module):
    """Layer-wise quantization step gamma and surrogate burst-level function B(r)."""

    def __init__(
        self,
        n_max: int = 20,
        gamma_init: float = 1.0,
        learnable_gamma: bool = True,
        gamma_param: str = "softplus",
        eps: float = 1e-6,
    ):
        super().__init__()
        self.n_max = int(n_max)
        self.learnable_gamma = learnable_gamma
        self.gamma_param = gamma_param
        self.eps = eps
        if gamma_param != "softplus":
            raise ValueError(f"Unknown gamma_param: {gamma_param}")

        gamma = _positive_gamma_init(float(gamma_init))
        if learnable_gamma:
            self.rho = nn.Parameter(_inv_softplus(gamma - eps))
        else:
            self.register_buffer("gamma", gamma)

    def get_gamma(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        if self.learnable_gamma:
            gamma = F.softplus(self.rho) + self.eps
        else:
            gamma = self.gamma.clamp_min(self.eps)
        if dtype is not None or device is not None:
            gamma = gamma.to(dtype=dtype if dtype is not None else gamma.dtype, device=device)
        return gamma

    def set_gamma(self, gamma: torch.Tensor | float) -> None:
        gamma = torch.as_tensor(gamma, dtype=torch.float32).detach().clamp_min(self.eps)
        if self.learnable_gamma:
            value = _inv_softplus(gamma.to(dtype=self.rho.dtype, device=self.rho.device) - self.eps)
            self.rho.data.copy_(value)
        else:
            self.gamma.data.copy_(gamma.to(dtype=self.gamma.dtype, device=self.gamma.device))

    def relsg_et(self, r: torch.Tensor, lambda_tail: torch.Tensor | float = 1.0) -> torch.Tensor:
        n_max = float(self.n_max)
        if not torch.is_tensor(lambda_tail):
            lambda_tail = torch.as_tensor(float(lambda_tail), dtype=r.dtype, device=r.device)
        else:
            lambda_tail = lambda_tail.to(dtype=r.dtype, device=r.device)
        lower_tail = torch.exp((r - 1).clamp(max=0))
        upper_tail = torch.exp((-(r - n_max)).clamp(max=0))
        lower = 1 + lambda_tail * (lower_tail - 1)
        upper = n_max + lambda_tail * (1 - upper_tail)
        return torch.where(r < 1, lower, torch.where(r <= n_max, r, upper))

    def box_et(self, r: torch.Tensor) -> torch.Tensor:
        n_max = float(self.n_max)
        return torch.where(
            r < 0,
            torch.zeros_like(r),
            torch.where(r <= n_max + 1, r, torch.full_like(r, n_max + 1)),
        )

    def forward(self, mem: torch.Tensor, surrogate: str = "relsg_et", lambda_tail: torch.Tensor | float = 1.0) -> torch.Tensor:
        gamma = self.get_gamma(dtype=mem.dtype, device=mem.device)
        r = mem / gamma
        if surrogate in ("relsg_et", "relsg-et", "relsg"):
            level = self.relsg_et(r, lambda_tail)
        elif surrogate in ("box_et", "box-et", "box"):
            level = self.box_et(r)
        else:
            raise ValueError(f"Unknown LBQ surrogate: {surrogate}")
        return gamma * level


class LBQLIFNeuron(nn.Module):
    """LIF neuron with the paper's Learnable Burst Quantization formulation."""

    def __init__(
        self,
        neuron_model: str = "LBQ",
        n_max: int = 20,
        learnable_gamma: bool = True,
        learnable_dynamics: bool = False,
        beta: float = 0.5,
        alpha: float = 0.5,
        gamma_init: float = 1.0,
        surrogate: str = "relsg_et",
        gamma_grad_mode: str = "full",
        lambda_tail_init: float = 1.0,
        learnable_lambda_tail: bool = False,
        gamma_param: str = "softplus",
        gamma_eps: float = 1e-6,
        gamma_init_mode: str = "manual",
        gamma_grad_scale: str = "none",
        emit_integer_levels: bool = False,
        level_quantizer: str = "floor",
    ):
        super().__init__()
        if neuron_model not in ("Binary", "Ternary", "LBQ"):
            raise ValueError(f"Unknown neuron_model: {neuron_model}")
        if level_quantizer not in ("floor", "round"):
            raise ValueError(f"Unknown level_quantizer: {level_quantizer}")
        if gamma_init_mode not in ("manual", "lsq_first_batch"):
            raise ValueError(f"Unknown gamma_init_mode: {gamma_init_mode}")
        if gamma_grad_scale not in ("none", "lsq"):
            raise ValueError(f"Unknown gamma_grad_scale: {gamma_grad_scale}")
        if not 0.0 <= lambda_tail_init <= 1.0:
            raise ValueError(f"lambda_tail_init must be in [0, 1], got {lambda_tail_init}.")

        self.neuron_model = neuron_model
        self.n_max = int(n_max)
        self.surrogate = surrogate
        self.gamma_grad_mode = gamma_grad_mode
        self.level_quantizer = level_quantizer
        self.gamma_init_mode = gamma_init_mode
        self.gamma_grad_scale = gamma_grad_scale
        self.gamma_eps = gamma_eps
        self.learnable_lambda_tail = learnable_lambda_tail
        self.gamma_param = gamma_param
        self.emit_integer_levels = emit_integer_levels
        self.binary_spike = BinaryATanSpike.apply
        self._gamma_lsq_initialized = gamma_init_mode == "manual"

        if learnable_lambda_tail:
            self.eta_tail = nn.Parameter(_unit_interval_logit(lambda_tail_init, gamma_eps, "lambda_tail_init"))
        else:
            self.register_buffer("lambda_tail", torch.as_tensor(lambda_tail_init, dtype=torch.float32))

        if learnable_dynamics:
            self.beta_param = nn.Parameter(_bounded_logit(beta))
            self.alpha_param = nn.Parameter(_bounded_logit(alpha))
        else:
            self.register_buffer("beta_param", torch.as_tensor(beta, dtype=torch.float32))
            self.register_buffer("alpha_param", torch.as_tensor(alpha, dtype=torch.float32))

        self.quantizer = LBQQuantizer(
            n_max=self.n_max,
            gamma_init=float(_positive_gamma_init(gamma_init).item()),
            learnable_gamma=learnable_gamma,
            gamma_param=gamma_param,
            eps=gamma_eps,
        )

    def _sync_gamma_after_init(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        if self.quantizer.learnable_gamma:
            dist.broadcast(self.quantizer.rho.data, src=0)
        else:
            dist.broadcast(self.quantizer.gamma.data, src=0)

    def _maybe_lsq_init_gamma(self, x_seq: torch.Tensor, beta: torch.Tensor) -> None:
        if self.neuron_model != "LBQ" or self._gamma_lsq_initialized:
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
            gamma = (2.0 * mean_abs / math.sqrt(float(self.n_max))).clamp_min(self.gamma_eps)
            self.quantizer.set_gamma(gamma)
            self._sync_gamma_after_init()
            self._gamma_lsq_initialized = True

    def _scale_gamma_gradient(self, gamma: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        if self.gamma_grad_scale != "lsq" or not gamma.requires_grad:
            return gamma
        scale = 1.0 / math.sqrt(max(1, x_seq.numel()) * float(self.n_max))
        return GradientScale.apply(gamma, scale)

    def _beta(self, dtype: torch.dtype, device) -> torch.Tensor:
        if isinstance(self.beta_param, nn.Parameter):
            beta = 0.5 + 0.5 * torch.sigmoid(self.beta_param)
        else:
            beta = self.beta_param
        return beta.to(dtype=dtype, device=device)

    def _alpha(self, dtype: torch.dtype, device) -> torch.Tensor:
        if isinstance(self.alpha_param, nn.Parameter):
            alpha = 0.5 + 0.5 * torch.sigmoid(self.alpha_param)
        else:
            alpha = self.alpha_param
        return alpha.to(dtype=dtype, device=device)

    def get_lambda_tail(self, dtype: torch.dtype | None = None, device=None) -> torch.Tensor:
        if self.learnable_lambda_tail:
            lambda_tail = torch.sigmoid(self.eta_tail)
        else:
            lambda_tail = self.lambda_tail
        if dtype is not None or device is not None:
            lambda_tail = lambda_tail.to(dtype=dtype if dtype is not None else lambda_tail.dtype, device=device)
        return lambda_tail

    def _get_burst_levels(self, mem: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
        r = mem / gamma
        levels = torch.round(r) if self.level_quantizer == "round" else torch.floor(r)
        return levels.clamp(0, self.n_max)

    def forward(self, input_seq: torch.Tensor) -> torch.Tensor:
        dtype = input_seq.dtype
        device = input_seq.device

        beta = self._beta(dtype, device)
        alpha = self._alpha(dtype, device)
        if self.neuron_model == "LBQ":
            self._maybe_lsq_init_gamma(input_seq, beta)
            gamma = self.quantizer.get_gamma(dtype=dtype, device=device)
            gamma = self._scale_gamma_gradient(gamma, input_seq)
            lambda_tail = self.get_lambda_tail(dtype=dtype, device=device)

        mem = torch.zeros_like(input_seq[0], device=device)
        out = torch.zeros_like(input_seq, device=device)

        for t in range(input_seq.shape[0]):
            mem = beta * mem + input_seq[t]

            if self.neuron_model == "Ternary":
                hard = torch.sign(mem)
                hard = torch.where(mem.abs() < 0.5, torch.zeros_like(hard), hard)
                spk = mem.clamp(-1, 1) + (hard - mem.clamp(-1, 1)).detach()
                reset_gate = hard.abs() > 0
                out[t] = spk
            elif self.neuron_model == "Binary":
                hard = (mem > 1).to(dtype)
                spk = self.binary_spike(mem - 1)
                reset_gate = hard > 0
                out[t] = spk
            else:
                levels = self._get_burst_levels(mem, gamma).detach()
                out[t] = LBQStraightThroughEstimator.apply(
                    mem,
                    gamma,
                    levels,
                    self.n_max,
                    self.surrogate,
                    self.gamma_grad_mode,
                    self.emit_integer_levels,
                    lambda_tail,
                )
                reset_gate = levels > 0

            mem = mem * (1 - alpha * reset_gate.to(dtype))

        return out


class TimeFlattenedModule(SpikingModule):
    def __init__(self, module, step=2):
        super().__init__()
        self.module = module
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.module(x)
        t, b = x.shape[:2]
        out = self.module(x.flatten(0, 1))
        return out.view(t, b, *out.shape[1:]).contiguous()


class StepWiseModule(SpikingModule):
    def __init__(self, module, step=2):
        super().__init__()
        self.module = module
        self.step = step

    def forward(self, x):
        if self._spiking is not True:
            return self.module(x)
        return torch.stack([self.module(x[i]) for i in range(self.step)])


class TemporalBatchNorm3d(SpikingModule):
    def __init__(self, bn: nn.BatchNorm2d, step=2):
        super().__init__()
        self.bn = nn.BatchNorm3d(
            bn.num_features,
            eps=bn.eps,
            momentum=bn.momentum,
            affine=bn.affine,
            track_running_stats=bn.track_running_stats,
        )
        self.step = step
        if bn.affine:
            self.bn.weight.data.copy_(bn.weight.data)
            self.bn.bias.data.copy_(bn.bias.data)
        if bn.track_running_stats:
            self.bn.running_mean.data.copy_(bn.running_mean.data)
            self.bn.running_var.data.copy_(bn.running_var.data)

    def forward(self, x):
        if self._spiking is not True:
            return self.bn(x.unsqueeze(2)).squeeze(2)
        out = x.permute(1, 2, 0, 3, 4)
        out = self.bn(out)
        return out.permute(2, 0, 1, 3, 4).contiguous()
