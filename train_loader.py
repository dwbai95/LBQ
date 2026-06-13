import random
from functools import partial
from typing import Callable

import numpy as np
import torch
import torch.utils.data
from torchvision import transforms


def _worker_init(worker_id, worker_seeding="all"):
    worker_info = torch.utils.data.get_worker_info()
    assert worker_info.id == worker_id
    if isinstance(worker_seeding, Callable):
        seed = worker_seeding(worker_info)
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32 - 1))
    elif worker_seeding == "all":
        np.random.seed(worker_info.seed % (2**32 - 1))


def create_loader(
    dataset,
    input_size,
    batch_size,
    is_training=False,
    re_prob=0.0,
    re_mode="const",
    mean=None,
    std=None,
    num_workers=1,
    pin_memory=False,
    persistent_workers=True,
    worker_seeding="all",
    sampler=None,
    resize=False,
):
    if is_training:
        transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(input_size[1]),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        if re_prob > 0:
            transform.transforms.append(transforms.RandomErasing(p=re_prob, value=0 if re_mode == "const" else "random"))
    elif resize:
        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(input_size[1]),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    dataset.transform = transform
    loader_args = dict(
        batch_size=batch_size,
        shuffle=(sampler is None and is_training),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=is_training,
        worker_init_fn=partial(_worker_init, worker_seeding=worker_seeding),
        persistent_workers=persistent_workers and num_workers > 0,
    )

    try:
        return torch.utils.data.DataLoader(dataset, **loader_args)
    except TypeError:
        loader_args.pop("persistent_workers")
        return torch.utils.data.DataLoader(dataset, **loader_args)
