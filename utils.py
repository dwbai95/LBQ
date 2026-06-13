import numpy as np
import torch
import json
import os
import re
from spikingjelly.datasets import cifar10_dvs
from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
import time
import math

def split_to_train_test_set(train_ratio: float, origin_dataset: torch.utils.data.Dataset, num_classes: int, random_split: bool = False):
    label_idx = [[] for _ in range(num_classes)]
    for i, item in enumerate(origin_dataset):
        y = item[1]
        if isinstance(y, np.ndarray) or isinstance(y, torch.Tensor):
            y = y.item()
        label_idx[y].append(i)
    train_idx = []
    test_idx = []
    if random_split:
        for i in range(num_classes):
            np.random.shuffle(label_idx[i])

    for i in range(num_classes):
        pos = math.ceil(len(label_idx[i]) * train_ratio)
        train_idx.extend(label_idx[i][:pos])
        test_idx.extend(label_idx[i][pos:])

    return torch.utils.data.Subset(origin_dataset, train_idx), torch.utils.data.Subset(origin_dataset, test_idx)


def load_data(dataset, dataset_dir, distributed, time_steps, world_size, rank):
    print("Loading data")

    st = time.time()
    if dataset == "CIFAR10DVS":
        origin_set = cifar10_dvs.CIFAR10DVS(root=os.path.join(dataset_dir, "CIFAR10DVS"), data_type='frame', frames_number=time_steps, split_by='number')
        dataset_train, dataset_test = split_to_train_test_set(0.9, origin_set, 10)
    elif dataset == "DVS128":
        root = os.path.join(dataset_dir, "DVS128Gesture")
        dataset_train = DVS128Gesture(root, train=True, data_type='frame', split_by='number', frames_number=time_steps)
        dataset_test = DVS128Gesture(root, train=False, data_type='frame', split_by='number', frames_number=time_steps)
    else:
        raise ValueError(f"Unsupported event dataset: {dataset}")
        
    print("Took", time.time() - st)

    print("Creating data loaders")
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(dataset_train, num_replicas=world_size, rank=rank, shuffle=True)
        test_sampler = torch.utils.data.distributed.DistributedSampler(dataset_test, num_replicas=world_size, rank=rank, shuffle=False)
        return dataset_train, dataset_test, train_sampler, test_sampler
    return dataset_train, dataset_test, None, None



def _slug(value, default="run"):
    text = str(value).strip()
    text = re.sub(r"[^0-9A-Za-z._+-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-_.")
    return text or default


def _fmt_float(value, precision=3):
    if value is None:
        return "none"
    value = float(value)
    if value == 0:
        return "0"
    return f"{value:.{precision}g}".replace("+", "")


def _short_dataset(value):
    aliases = {
        "CIFAR10": "C10",
        "CIFAR100": "C100",
        "IMAGENET1K": "IN1K",
        "CIFAR10DVS": "C10DVS",
        "DVS128": "DVS128",
    }
    text = str(value).strip()
    return aliases.get(text.upper(), _slug(text))


def _short_arch(value):
    text = str(value).strip()
    return re.sub(r"^ResNet", "R", text, flags=re.IGNORECASE)


def _short_variant(args):
    neuron_model = str(args.neuron_model).strip().lower()
    surrogate = str(getattr(args, "surrogate", "relsg_et")).replace("_et", "").lower()
    learnable_gamma = bool(getattr(args, "learnable_gamma", False))
    quantizer = str(getattr(args, "level_quantizer", "floor")).strip().lower()

    if neuron_model == "binary":
        return "bin"
    if neuron_model == "ternary":
        return "ter"
    if neuron_model == "lbq":
        prefix = "lbq" if learnable_gamma else "fbq"
        suffix = "r" if quantizer == "round" else ""
        return f"{prefix}{surrogate}{suffix}"
    return training_variant_key(args)


def training_variant_key(args):
    neuron_model = str(args.neuron_model).strip().lower()
    surrogate = str(getattr(args, "surrogate", "relsg_et")).lower()
    learnable_gamma = bool(getattr(args, "learnable_gamma", False))

    if neuron_model == "binary":
        return "binary_arctan"
    if neuron_model == "ternary":
        return "ternary"
    if neuron_model == "lbq":
        quantizer = str(getattr(args, "level_quantizer", "floor")).strip().lower()
        quantizer_suffix = "_round" if quantizer == "round" else ""
        if learnable_gamma:
            return f"lbq_{surrogate}{quantizer_suffix}"
        return f"fixed_burst_{surrogate}{quantizer_suffix}"
    return _slug(f"{neuron_model}_{surrogate}", default="variant").lower()


def make_experiment_name(args):
    explicit_name = getattr(args, "run_name", "")
    if explicit_name:
        name = _slug(explicit_name)
    else:
        neuron_model = str(args.neuron_model).strip().lower()
        optimizer = str(args.optimizer).lower()
        parts = [
            _short_dataset(args.dataset),
            _short_arch(args.architecture),
            f"T{args.time_steps}",
            _short_variant(args),
        ]

        if neuron_model != "binary":
            parts.append(f"N{args.n_max}")
            parts.append(f"g{_fmt_float(args.gamma_init)}")
            gamma_init_mode = getattr(args, "gamma_init_mode", "manual")
            if gamma_init_mode != "manual":
                parts.append(f"gi-{_slug(gamma_init_mode)}")
            gamma_grad_scale = getattr(args, "gamma_grad_scale", "none")
            if gamma_grad_scale != "none":
                parts.append(f"gs-{_slug(gamma_grad_scale)}")

        if getattr(args, "beta", 0.85) != 0.85:
            parts.append(f"b{_fmt_float(args.beta)}")
        if getattr(args, "alpha", 0.85) != 0.85:
            parts.append(f"a{_fmt_float(args.alpha)}")
        if optimizer != "sgd":
            parts.append(optimizer)
        if getattr(args, "learning_rate", 0.1) != 0.1:
            parts.append(f"lr{_fmt_float(args.learning_rate)}")

        if getattr(args, "warmup_epochs", 0):
            parts.append(f"wu{args.warmup_epochs}")
        if getattr(args, "weight_decay", 1e-4) != 1e-4:
            parts.append(f"wd{_fmt_float(args.weight_decay)}")
        if getattr(args, "surrogate", "relsg_et") == "relsg_et" and getattr(args, "lambda_tail_init", 1.0) != 1.0:
            parts.append(f"lt{_fmt_float(args.lambda_tail_init)}")
        if getattr(args, "learnable_lambda_tail", False):
            parts.append("llt")
        if getattr(args, "torch_compile", False):
            parts.append(f"tc-{_slug(getattr(args, 'compile_mode', 'default'))}")
        if not getattr(args, "deterministic", True):
            parts.append("nondet")
        if getattr(args, "tf32", False):
            parts.append("tf32")
        if not getattr(args, "reset_net_each_batch", True):
            parts.append("noreset")
        if getattr(args, "batch_size", 128) != 128:
            parts.append(f"batch{args.batch_size}")
        parts.append(f"e{args.num_epochs}")
        if getattr(args, "seed", 2025) != 2025:
            parts.append(f"s{getattr(args, 'seed', 2025)}")
        name = "_".join(_slug(part) for part in parts)

    run_tag = getattr(args, "run_tag", "")
    if run_tag:
        name = f"{name}_{_slug(run_tag)}"
    return name


def make_training_output_paths(args, experiment_name):
    master_path = os.path.abspath(os.path.expanduser(args.master_path))
    layout = getattr(args, "output_layout", "classified")

    if layout == "flat":
        log_dir = os.path.join(master_path, "log")
        checkpoint_dir = os.path.join(master_path, "model_save")
        return {
            "layout": "flat",
            "run_dir": master_path,
            "log_dir": log_dir,
            "checkpoint_dir": checkpoint_dir,
            "log_path": os.path.join(log_dir, f"{experiment_name}.log"),
            "best_model_path": os.path.join(checkpoint_dir, f"{experiment_name}.pth"),
            "manifest_path": os.path.join(log_dir, f"{experiment_name}.manifest.json"),
        }

    variant = training_variant_key(args)
    run_dir = os.path.join(
        master_path,
        "runs",
        _slug(args.dataset),
        _slug(args.architecture),
        _slug(variant),
        _slug(experiment_name),
    )
    log_dir = os.path.join(run_dir, "logs")
    checkpoint_dir = os.path.join(run_dir, "checkpoints")
    return {
        "layout": "classified",
        "run_dir": run_dir,
        "log_dir": log_dir,
        "checkpoint_dir": checkpoint_dir,
        "log_path": os.path.join(log_dir, "train.log"),
        "best_model_path": os.path.join(checkpoint_dir, "best.pth"),
        "manifest_path": os.path.join(run_dir, "run_manifest.json"),
    }


def _json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return str(value)


def write_run_manifest(path, args, experiment_name, output_paths):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "experiment_name": experiment_name,
        "variant": training_variant_key(args),
        "dataset": args.dataset,
        "architecture": args.architecture,
        "time_steps": args.time_steps,
        "output_paths": output_paths,
        "args": {key: _json_safe(value) for key, value in vars(args).items()},
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
