#!/usr/bin/env python3
"""Train LBQ models with the paper's published dataset protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch.distributed as dist
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from config import apply_overrides, load_config, neuron_kwargs
from data import build_loaders
from model.spike_layer import LIFAct
from model.spike_model import SpikeModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML experiment configuration")
    parser.add_argument("--data-path", default=None, help="Override the dataset root")
    parser.add_argument("--output-dir", default=None, help="Override the run root")
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:N")
    parser.add_argument("--resume", default=None, help="Checkpoint to resume")
    parser.add_argument("--run-name", default=None, help="Explicit output run name")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-process batch size")
    parser.add_argument("--time-steps", type=int, default=None, help="Override simulation timesteps")
    parser.add_argument("--n-max", type=int, default=None, help="Override maximum burst level")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="Run one synthetic train/eval batch")
    return parser.parse_args()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def setup_runtime(requested_device: str | None) -> tuple[int, int, int, torch.device]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("Distributed training requires CUDA/NCCL")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, world_size, local_rank, torch.device("cuda", local_rank)
    if requested_device:
        device = torch.device(requested_device)
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {device}")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    return rank, world_size, local_rank, device


def seed_everything(seed: int, deterministic: bool, tf32: bool) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda"):
        torch.cuda.set_rng_state_all(state["cuda"])


def gather_rng_states(world_size: int) -> list[dict[str, Any]]:
    local_state = capture_rng_state()
    if not dist.is_initialized():
        return [local_state]
    gathered: list[dict[str, Any] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_state)
    return [state for state in gathered if state is not None]


def build_backbone(config: dict[str, Any], num_classes: int) -> nn.Module:
    dataset = config["dataset"]
    architecture = str(config["architecture"]).lower().replace("-", "").replace("_", "")
    if dataset == "CIFAR10":
        from model.resnet.cifar10 import ResNet19, ResNet20

        factories = {"resnet19": ResNet19, "resnet20": ResNet20}
    elif dataset == "CIFAR100":
        from model.resnet.cifar100 import ResNet19, ResNet20

        factories = {"resnet19": ResNet19, "resnet20": ResNet20}
    elif dataset == "IMAGENET1K":
        from model.resnet.imagenet1k import ResNet18, ResNet34

        factories = {"resnet18": ResNet18, "resnet34": ResNet34}
    elif dataset == "CIFAR10DVS":
        from model.resnet.cifar10dvs import ResNet18, ResNet20

        factories = {"resnet18": ResNet18, "resnet20": ResNet20}
    elif dataset == "DVS128":
        from model.resnet.dvs128 import ResNet19, ResNet20

        factories = {"resnet19": ResNet19, "resnet20": ResNet20}
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if architecture not in factories:
        raise ValueError(f"Unsupported architecture {config['architecture']} for {dataset}")
    return factories[architecture]()


def build_model(config: dict[str, Any], num_classes: int) -> SpikeModel:
    model = SpikeModel(
        build_backbone(config, num_classes),
        time_steps=int(config["time_steps"]),
        neuron_kwargs=neuron_kwargs(config),
    )
    model.set_spike_state(True)
    return model


def build_optimizer(model: nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    name = str(config["optimizer"]).lower()
    common = {
        "lr": float(config["learning_rate"]),
        "weight_decay": float(config["weight_decay"]),
    }
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            momentum=float(config["momentum"]),
            nesterov=bool(config["nesterov"]),
            **common,
        )
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **common)
    raise ValueError(f"Unsupported optimizer: {config['optimizer']}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]):
    epochs = int(config["num_epochs"])
    warmup = int(config["warmup_epochs"])
    eta_min = float(config["min_learning_rate"])
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=eta_min)

    base_lr = float(config["learning_rate"])
    minimum_factor = eta_min / base_lr if base_lr else 0.0

    def factor(epoch: int) -> float:
        if epoch < warmup:
            return float(epoch + 1) / warmup
        progress = min(1.0, float(epoch - warmup) / max(1, epochs - warmup - 1))
        return minimum_factor + (1.0 - minimum_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_mixup(config: dict[str, Any], num_classes: int):
    mixup_alpha = float(config["mixup"])
    cutmix_alpha = float(config["cutmix"])
    if mixup_alpha <= 0 and cutmix_alpha <= 0:
        return None
    try:
        from timm.data import Mixup
    except ImportError as exc:
        raise RuntimeError("Mixup/CutMix requires timm; install requirements.txt") from exc
    return Mixup(
        mixup_alpha=mixup_alpha,
        cutmix_alpha=cutmix_alpha,
        prob=1.0,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=float(config["label_smoothing"]),
        num_classes=num_classes,
    )


def reduce_metrics(loss_sum: float, correct: int, count: int, device: torch.device):
    totals = torch.tensor([loss_sum, float(correct), float(count)], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return float(totals[0] / totals[2]), float(totals[1] / totals[2])


def run_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    mixup,
    label_smoothing: float,
    rank: int,
    smoke_test: bool,
):
    training = optimizer is not None
    model.train(training)
    hard_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    soft_criterion = nn.CrossEntropyLoss()
    loss_sum, correct, count = 0.0, 0, 0
    iterator = tqdm(loader, disable=rank != 0, leave=False, desc="train" if training else "eval")
    for batch_index, (images, targets) in enumerate(iterator):
        images = images.to(device, non_blocking=True).float()
        targets = targets.to(device, non_blocking=True)
        accuracy_targets = targets
        criterion = hard_criterion
        if training and mixup is not None:
            images, targets = mixup(images, targets)
            accuracy_targets = targets.argmax(dim=1)
            criterion = soft_criterion
        if training:
            optimizer.zero_grad(set_to_none=True)
        amp_enabled = scaler.is_enabled()
        with torch.set_grad_enabled(training), autocast(device_type=device.type, enabled=amp_enabled):
            outputs = model(images)
            loss = criterion(outputs, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at batch {batch_index}: {float(loss)}")
        if training:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        batch_count = images.shape[0]
        loss_sum += float(loss.detach()) * batch_count
        correct += int((outputs.detach().argmax(1) == accuracy_targets).sum())
        count += batch_count
        if smoke_test:
            break
    if count == 0:
        raise RuntimeError("No batches were processed")
    return reduce_metrics(loss_sum, correct, count, device)


def gamma_summary(model: nn.Module) -> dict[str, float]:
    values = [
        float(module.act.get_gamma(dtype=torch.float32).detach().cpu())
        for module in model.modules()
        if isinstance(module, LIFAct)
    ]
    return {
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def main() -> None:
    cli = parse_args()
    config = load_config(cli.config)
    config = apply_overrides(
        config,
        {
            "data_path": cli.data_path,
            "output_dir": cli.output_dir,
            "device": cli.device,
            "resume": cli.resume,
            "run_name": cli.run_name,
            "num_epochs": cli.epochs,
            "batch_size": cli.batch_size,
            "time_steps": cli.time_steps,
            "n_max": cli.n_max,
            "amp": cli.amp,
            "wandb": cli.wandb,
        },
    )
    rank, world_size, _, device = setup_runtime(cli.device)
    seed_everything(int(config["seed"]), bool(config["deterministic"]), bool(config["tf32"]))
    train_loader, val_loader, train_sampler, val_sampler, classes = build_loaders(
        config, rank, world_size, smoke_test=cli.smoke_test
    )
    model = build_model(config, classes).to(device)
    if world_size > 1:
        model = DDP(
            model,
            device_ids=[device.index],
            output_device=device.index,
            find_unused_parameters=False,
        )
    raw_model = model.module if isinstance(model, DDP) else model
    optimizer = build_optimizer(raw_model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = GradScaler("cuda", enabled=bool(config["amp"]) and device.type == "cuda")
    mixup = build_mixup(config, classes)

    runtime_only = {
        "config_path",
        "data_path",
        "device",
        "output_dir",
        "resume",
        "run_name",
        "wandb",
        "wandb_entity",
        "wandb_project",
    }
    config_for_hash = {key: value for key, value in config.items() if key not in runtime_only}
    config_hash = hashlib.sha256(
        json.dumps(config_for_hash, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    default_name = (
        f"{config['dataset'].lower()}_{str(config['architecture']).lower()}_"
        f"t{config['time_steps']}_n{config['n_max']}_{config['surrogate']}_seed{config['seed']}"
    )
    run_name = str(config["run_name"] or default_name)
    output_root = Path(config["output_dir"]).expanduser().resolve()
    run_dir = output_root / ("smoke" if cli.smoke_test else "runs") / run_name
    if not cli.smoke_test and not config["resume"] and (run_dir / "checkpoint_last.pth").exists():
        raise FileExistsError(
            f"Run already exists: {run_dir}. Use --resume with checkpoint_last.pth or choose --run-name."
        )
    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(
            run_dir / "config_effective.json",
            {**config, "world_size": world_size, "device": str(device), "config_sha256": config_hash},
        )

    start_epoch, best_accuracy, best_epoch, history = 0, -math.inf, None, []
    resume = str(config["resume"] or "")
    if resume:
        checkpoint = torch.load(Path(resume).expanduser(), map_location="cpu", weights_only=False)
        if checkpoint.get("config_sha256") != config_hash:
            raise RuntimeError("Refusing to resume: checkpoint configuration does not match")
        raw_model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        rng_by_rank = checkpoint.get("rng_by_rank", [])
        if len(rng_by_rank) == world_size:
            restore_rng_state(rng_by_rank[rank])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_accuracy = float(checkpoint["best_accuracy"])
        best_epoch = checkpoint["best_epoch"]
        history = list(checkpoint["history"])

    wandb_module = None
    if bool(config["wandb"]) and rank == 0:
        try:
            import wandb as wandb_module
        except ImportError as exc:
            raise RuntimeError("wandb logging was requested but wandb is not installed") from exc
        wandb_module.init(
            project=str(config["wandb_project"]),
            entity=str(config["wandb_entity"] or "") or None,
            name=run_name,
            config=config,
            dir=run_dir,
        )

    target_epochs = 1 if cli.smoke_test else int(config["num_epochs"])
    try:
        for epoch in range(start_epoch, target_epochs):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            if val_sampler is not None:
                val_sampler.set_epoch(epoch)
            learning_rate = optimizer.param_groups[0]["lr"]
            train_loss, train_accuracy = run_epoch(
                model,
                train_loader,
                device,
                optimizer,
                scaler,
                mixup,
                float(config["label_smoothing"]),
                rank,
                cli.smoke_test,
            )
            val_loss, val_accuracy = run_epoch(
                model,
                val_loader,
                device,
                None,
                scaler,
                None,
                0.0,
                rank,
                cli.smoke_test,
            )
            scheduler.step()
            improved = val_accuracy > best_accuracy
            if improved:
                best_accuracy, best_epoch = val_accuracy, epoch + 1
            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "best_accuracy": best_accuracy,
                "best_epoch": best_epoch,
                "learning_rate": learning_rate,
                "gamma": gamma_summary(raw_model),
                "time_utc": now(),
            }
            history.append(row)
            rng_by_rank = gather_rng_states(world_size)
            if rank == 0:
                checkpoint = {
                    "format_version": 1,
                    "config_sha256": config_hash,
                    "config": config,
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                    "best_accuracy": best_accuracy,
                    "best_epoch": best_epoch,
                    "history": history,
                    "rng_by_rank": rng_by_rank,
                    "saved_at": now(),
                }
                atomic_torch_save(checkpoint, run_dir / "checkpoint_last.pth")
                if improved:
                    atomic_torch_save(checkpoint, run_dir / "checkpoint_best.pth")
                atomic_json(run_dir / "history.json", history)
                print(
                    f"epoch={epoch + 1}/{target_epochs} "
                    f"train_acc={100 * train_accuracy:.2f}% val_acc={100 * val_accuracy:.2f}% "
                    f"best={100 * best_accuracy:.2f}% lr={learning_rate:.6g}"
                )
                if wandb_module is not None:
                    wandb_module.log(row, step=epoch + 1)
            if dist.is_initialized():
                dist.barrier()
    finally:
        if wandb_module is not None:
            wandb_module.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
