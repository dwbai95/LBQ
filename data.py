"""Dataset pipelines used by the paper training protocol."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset, TensorDataset
from torchvision import datasets, transforms
from torchvision.transforms import AutoAugmentPolicy


class Cutout:
    """Mask one square region, matching the LM-HT CIFAR protocol."""

    def __init__(self, length: int) -> None:
        self.length = int(length)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        center_y = int(np.random.randint(height))
        center_x = int(np.random.randint(width))
        half = self.length // 2
        y1, y2 = max(0, center_y - half), min(height, center_y + half)
        x1, x2 = max(0, center_x - half), min(width, center_x + half)
        image = image.clone()
        image[..., y1:y2, x1:x2] = 0
        return image


def _static_datasets(config: dict):
    dataset_name = config["dataset"]
    data_path = Path(config["data_path"]).expanduser()
    use_autoaugment = bool(config["autoaugment"])
    if dataset_name in {"CIFAR10", "CIFAR100"}:
        dataset_type = datasets.CIFAR10 if dataset_name == "CIFAR10" else datasets.CIFAR100
        classes = 10 if dataset_name == "CIFAR10" else 100
        if dataset_name == "CIFAR10":
            mean = (0.4914, 0.4822, 0.4465)
            std = (0.2023, 0.1994, 0.2010)
        else:
            mean = tuple(value / 255.0 for value in (129.3, 124.1, 112.4))
            std = tuple(value / 255.0 for value in (68.2, 65.4, 70.4))
        train_ops = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        if use_autoaugment:
            train_ops.append(transforms.AutoAugment(AutoAugmentPolicy.CIFAR10, fill=128))
        train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
        if int(config["cutout_length"]) > 0:
            train_ops.append(Cutout(int(config["cutout_length"])))
        train_set = dataset_type(
            root=data_path,
            train=True,
            transform=transforms.Compose(train_ops),
            download=bool(config["download"]),
        )
        val_set = dataset_type(
            root=data_path,
            train=False,
            transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)]),
            download=bool(config["download"]),
        )
        return train_set, val_set, classes

    if dataset_name == "IMAGENET1K":
        root = data_path / "Imagenet-1k" if (data_path / "Imagenet-1k").is_dir() else data_path
        normalize = transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )
        train_ops = [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
        if use_autoaugment:
            train_ops.append(transforms.AutoAugment(AutoAugmentPolicy.IMAGENET, fill=128))
        train_ops.extend([transforms.ToTensor(), normalize])
        val_ops = [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize]
        return (
            datasets.ImageFolder(root / "train", transform=transforms.Compose(train_ops)),
            datasets.ImageFolder(root / "val", transform=transforms.Compose(val_ops)),
            1000,
        )
    raise ValueError(f"Not a static dataset: {dataset_name}")


def _class_balanced_split(dataset: Dataset, train_ratio: float, num_classes: int):
    indices_by_class = [[] for _ in range(num_classes)]
    for index in range(len(dataset)):
        target = dataset[index][1]
        if isinstance(target, (np.ndarray, torch.Tensor)):
            target = int(target.item())
        indices_by_class[int(target)].append(index)
    train_indices, val_indices = [], []
    for indices in indices_by_class:
        split = math.ceil(len(indices) * train_ratio)
        train_indices.extend(indices[:split])
        val_indices.extend(indices[split:])
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def _event_datasets(config: dict):
    try:
        from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS
        from spikingjelly.datasets.dvs128_gesture import DVS128Gesture
    except ImportError as exc:
        raise RuntimeError("Event datasets require spikingjelly; install requirements.txt") from exc

    root = Path(config["data_path"]).expanduser()
    frames = int(config["time_steps"])
    if config["dataset"] == "CIFAR10DVS":
        dataset = CIFAR10DVS(
            root / "CIFAR10DVS",
            data_type="frame",
            frames_number=frames,
            split_by="number",
        )
        train_set, val_set = _class_balanced_split(dataset, 0.9, 10)
        return train_set, val_set, 10
    if config["dataset"] == "DVS128":
        kwargs = {"data_type": "frame", "frames_number": frames, "split_by": "number"}
        return (
            DVS128Gesture(root / "DVS128Gesture", train=True, **kwargs),
            DVS128Gesture(root / "DVS128Gesture", train=False, **kwargs),
            11,
        )
    raise ValueError(f"Not an event dataset: {config['dataset']}")


def _synthetic_datasets(config: dict):
    event = config["dataset"] in {"CIFAR10DVS", "DVS128"}
    classes = {"CIFAR10": 10, "CIFAR100": 100, "IMAGENET1K": 1000, "CIFAR10DVS": 10, "DVS128": 11}[
        config["dataset"]
    ]
    resolution = 224 if config["dataset"] == "IMAGENET1K" else (128 if event else 32)
    channels = 2 if event else 3
    shape = (int(config["time_steps"]), channels, resolution, resolution) if event else (channels, resolution, resolution)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    size = max(4, min(8, int(config["batch_size"]) * 2))
    images = torch.rand((size, *shape), generator=generator)
    targets = torch.arange(size) % classes
    dataset = TensorDataset(images, targets)
    return dataset, dataset, classes


def build_loaders(config: dict, rank: int, world_size: int, smoke_test: bool = False):
    if smoke_test:
        train_set, val_set, classes = _synthetic_datasets(config)
    elif config["dataset"] in {"CIFAR10", "CIFAR100", "IMAGENET1K"}:
        train_set, val_set, classes = _static_datasets(config)
    else:
        train_set, val_set, classes = _event_datasets(config)

    distributed = world_size > 1
    train_sampler = DistributedSampler(train_set, world_size, rank, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_set, world_size, rank, shuffle=False) if distributed else None
    batch_size = min(int(config["batch_size"]), len(train_set)) if smoke_test else int(config["batch_size"])
    common = {
        "batch_size": batch_size,
        "num_workers": 0 if smoke_test else int(config["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_set,
        sampler=train_sampler,
        shuffle=train_sampler is None,
        drop_last=not smoke_test,
        **common,
    )
    val_loader = DataLoader(
        val_set,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return train_loader, val_loader, train_sampler, val_sampler, classes
