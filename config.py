"""Configuration loading and translation to LBQ neuron arguments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REQUIRED_KEYS = {
    "dataset",
    "architecture",
    "time_steps",
    "n_max",
    "batch_size",
    "num_epochs",
    "optimizer",
    "learning_rate",
}


DEFAULTS: dict[str, Any] = {
    "neuron_model": "LBQ",
    "learnable_gamma": True,
    "learnable_dynamics": False,
    "beta": 0.85,
    "alpha": 0.85,
    "gamma_init": 0.5,
    "gamma_init_mode": "manual",
    "gamma_param": "softplus",
    "surrogate": "relsg_et",
    "level_quantizer": "floor",
    "gamma_grad_mode": "full",
    "gamma_grad_scale": "none",
    "lambda_tail_init": 0.5,
    "learnable_lambda_tail": True,
    "burst_reset_mode": "subtractive",
    "limiting_resting": False,
    "momentum": 0.9,
    "nesterov": False,
    "weight_decay": 0.0,
    "warmup_epochs": 0,
    "min_learning_rate": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "label_smoothing": 0.0,
    "autoaugment": False,
    "cutout_length": 0,
    "num_workers": 2,
    "seed": 42,
    "deterministic": True,
    "amp": True,
    "tf32": False,
    "download": False,
    "data_path": "./data",
    "output_dir": "./runs",
    "run_name": "",
    "resume": "",
    "wandb": False,
    "wandb_project": "lbq",
    "wandb_entity": "",
}


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"Config must be a YAML mapping: {path}")
    unknown = sorted(set(raw) - (set(DEFAULTS) | REQUIRED_KEYS))
    if unknown:
        raise ValueError(f"Unknown config keys: {', '.join(unknown)}")
    config = {**DEFAULTS, **raw}
    missing = sorted(REQUIRED_KEYS - raw.keys())
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")
    config["dataset"] = str(config["dataset"]).upper().replace("-", "")
    _validate(config)
    config["config_path"] = str(path)
    return config


def _validate(config: dict[str, Any]) -> None:
    if config["dataset"] not in {"CIFAR10", "CIFAR100", "IMAGENET1K", "CIFAR10DVS", "DVS128"}:
        raise ValueError(f"Unsupported dataset: {config['dataset']}")
    if config["neuron_model"] not in {"LBQ", "Binary", "Ternary"}:
        raise ValueError(f"Unsupported neuron_model: {config['neuron_model']}")
    if config["surrogate"] not in {"relsg_et", "box_et"}:
        raise ValueError(f"Unsupported surrogate: {config['surrogate']}")
    if int(config["n_max"]) < 1:
        raise ValueError("n_max must be positive")
    if int(config["time_steps"]) < 1:
        raise ValueError("time_steps must be positive")
    if int(config["num_epochs"]) < 1:
        raise ValueError("num_epochs must be positive")
    if int(config["batch_size"]) < 1:
        raise ValueError("batch_size must be positive")
    if int(config["warmup_epochs"]) >= int(config["num_epochs"]):
        raise ValueError("warmup_epochs must be smaller than num_epochs")


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    updated = {**config, **{key: value for key, value in overrides.items() if value is not None}}
    _validate(updated)
    return updated


def neuron_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    condition = "Bursting" if config["neuron_model"] == "LBQ" else config["neuron_model"]
    return {
        "spiking_condition": condition,
        "n_levels": int(config["n_max"]),
        "trainable": bool(config["learnable_gamma"]),
        "trainable_dynamics": bool(config["learnable_dynamics"]),
        "beta": float(config["beta"]),
        "beta_spike": float(config["alpha"]),
        "gamma_init": float(config["gamma_init"]),
        "gamma_init_mode": str(config["gamma_init_mode"]),
        "gamma_param": str(config["gamma_param"]),
        "surrogate": str(config["surrogate"]),
        "burst_rounding": str(config["level_quantizer"]),
        "gamma_grad_mode": str(config["gamma_grad_mode"]),
        "gamma_grad_scale": str(config["gamma_grad_scale"]),
        "tail_scale": float(config["lambda_tail_init"]),
        "trainable_tail_scale": bool(config["learnable_lambda_tail"]),
        "burst_reset_mode": str(config["burst_reset_mode"]),
        "limiting_resting": bool(config["limiting_resting"]),
    }
