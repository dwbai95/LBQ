import os
import random
import logging
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import datasets, transforms
from torch.utils.data import DistributedSampler
import autoaugment
import signal
from utils import (
    load_data,
    make_experiment_name,
    make_training_output_paths,
    write_run_manifest,
)
from train_evaluate import train_one_epoch, evaluate
from model.spike_model import SpikingModel
from model.spike_layer import LBQLIFNeuron

from train_loader import create_loader
import sys

try:
    from timm.data import Mixup
except ImportError:
    Mixup = None


def set_seed(seed=2025, deterministic=True, tf32=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    if tf32:
        torch.set_float32_matmul_precision("high")


def setup():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        world_size=world_size,
        rank=rank,
    )
    return rank, local_rank, world_size


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def signal_handler(sig, frame):
    cleanup()
    sys.exit(0)


def collect_lbq_parameters(model):
    table = []
    for name, module in model.named_modules():
        if isinstance(module, LBQLIFNeuron):
            gamma = module.quantizer.get_gamma(dtype=torch.float32).detach().cpu().item()
            beta = module._beta(torch.float32, module.beta_param.device).detach().cpu().item()
            alpha = module._alpha(torch.float32, module.alpha_param.device).detach().cpu().item()
            lambda_tail = module.get_lambda_tail(dtype=torch.float32).detach().cpu().item()
            table.append((name, gamma, beta, alpha, lambda_tail))
    return table


def append_lbq_parameter_log(path, epoch, table):
    with open(path, "a") as f:
        for name, gamma, beta, alpha, lambda_tail in table:
            f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "layer": name,
                        "gamma": gamma,
                        "beta": beta,
                        "alpha": alpha,
                        "lambda_tail": lambda_tail,
                    }
                )
                + "\n"
            )


def _checkpoint_map_location(device):
    if isinstance(device, int):
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device}")
        return torch.device("cpu")
    return device


def _extract_model_state(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    return checkpoint


def _strip_module_prefix(state_dict):
    if not any(key.startswith("module.") for key in state_dict):
        return state_dict
    return {
        key[len("module."):] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }


def load_resume_checkpoint(model, resume_path, device, strict=True):
    resume_path = os.path.abspath(os.path.expanduser(resume_path))
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

    checkpoint = torch.load(resume_path, map_location=_checkpoint_map_location(device))
    state_dict = _extract_model_state(checkpoint)
    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported checkpoint format: {resume_path}")

    state_dict = _strip_module_prefix(state_dict)
    incompatible = model.load_state_dict(state_dict, strict=strict)
    return resume_path, incompatible


def unwrap_model_for_state_dict(model):
    while True:
        if hasattr(model, "module"):
            model = model.module
            continue
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
            continue
        break
    return model


def is_main_process(rank, world_size):
    return rank == 0 or world_size == 1


def parse_gpu_ids(gpu_ids):
    if not gpu_ids:
        return []
    if isinstance(gpu_ids, (list, tuple)):
        raw_parts = gpu_ids
    else:
        raw_parts = str(gpu_ids).split(",")
    parsed = []
    for part in raw_parts:
        item = str(part).strip()
        if not item:
            continue
        if item.startswith("cuda:"):
            item = item.split(":", 1)[1]
        parsed.append(item)
    return parsed


def create_mixup(**kwargs):
    if Mixup is None:
        raise RuntimeError("timm is required for Mixup/CutMix. Install it with `pip install timm`.")
    return Mixup(**kwargs)


def resolve_non_distributed_device(args):
    requested_device = str(args.device).strip()
    if not requested_device:
        requested_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested_device == "cpu" or not requested_device.startswith("cuda"):
        return torch.device(requested_device)
    if not torch.cuda.is_available():
        return torch.device("cpu")

    gpu_ids = parse_gpu_ids(getattr(args, "gpu_ids", ""))
    if gpu_ids:
        return torch.device(f"cuda:{gpu_ids[0]}")
    return torch.device(requested_device)


def args_to_wandb_config(args, experiment_name, learning_rate):
    config = {}
    for key, value in vars(args).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            config[key] = value
        elif isinstance(value, (list, tuple)):
            config[key] = list(value)
        else:
            config[key] = str(value)
    config["experiment_name"] = experiment_name
    config["effective_learning_rate"] = learning_rate
    config["command"] = " ".join(sys.argv)
    return config


def parse_wandb_tags(tags):
    if not tags:
        return None
    if isinstance(tags, (list, tuple)):
        return [str(tag) for tag in tags if str(tag)]
    return [tag.strip() for tag in str(tags).split(",") if tag.strip()]


def init_wandb(args, experiment_name, rank, world_size, log_dir, learning_rate):
    if not args.wandb or not is_main_process(rank, world_size):
        return None

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("wandb is enabled but the package is not installed. Install it with `pip install wandb`.") from exc

    wandb_dir = args.wandb_dir or os.path.join(log_dir, "wandb")
    os.makedirs(wandb_dir, exist_ok=True)

    init_kwargs = {
        "project": args.wandb_project,
        "name": args.wandb_run_name or experiment_name,
        "config": args_to_wandb_config(args, experiment_name, learning_rate),
        "dir": wandb_dir,
        "resume": args.wandb_resume,
    }
    optional_args = {
        "entity": args.wandb_entity,
        "group": args.wandb_group,
        "id": args.wandb_id,
        "mode": args.wandb_mode,
    }
    init_kwargs.update({key: value for key, value in optional_args.items() if value})
    tags = parse_wandb_tags(args.wandb_tags)
    if tags:
        init_kwargs["tags"] = tags

    wandb.init(**init_kwargs)
    wandb.define_metric("epoch")
    wandb.define_metric("train/*", step_metric="epoch")
    wandb.define_metric("test/*", step_metric="epoch")
    wandb.define_metric("best/*", step_metric="epoch")
    wandb.define_metric("lr", step_metric="epoch")
    wandb.define_metric("gamma/*", step_metric="epoch")

    message = f"Weights & Biases logging enabled: project={args.wandb_project}, run={init_kwargs['name']}"
    print(f"[INFO] {message}")
    logging.info(message)
    return wandb


def wandb_watch_model(wandb_logger, model, args):
    if wandb_logger is None or not args.wandb_watch:
        return
    wandb_logger.watch(
        unwrap_model_for_state_dict(model),
        log=args.wandb_watch_log,
        log_freq=max(1, args.wandb_log_interval),
    )


def finish_wandb(wandb_logger):
    if wandb_logger is not None:
        wandb_logger.finish()


def train_loop(rank, world_size, num_epochs, net, train_loader, test_loader,
               optimizer, scheduler, criterion, aug, trivial_aug, mixup_fn, best_model_path,
               train_sampler, test_sampler, scaler, device, gamma_log_path=None, gamma_log_interval=1,
               start_epoch=0, reset_each_batch=True, use_amp=True, progress_bar=True,
               wandb_logger=None, wandb_log_interval=1):
    best_acc = 0.0

    decay_start = int(0.7 * num_epochs)
    decay_length = num_epochs - decay_start

    for epoch in range(start_epoch, num_epochs):
        if mixup_fn is not None and epoch >= decay_start:
            factor = 1 - (epoch - decay_start) / decay_length
            mixup_fn.mix_prob = factor
            mixup_fn._label_smoothing = 0.1 * factor
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
            test_sampler.set_epoch(epoch)
        if is_main_process(rank, world_size):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            logging.info(f"Epoch {epoch + 1}/{num_epochs}")

        train_loss, train_acc = train_one_epoch(
            net,
            device,
            train_loader,
            optimizer,
            criterion,
            aug,
            trivial_aug,
            mixup_fn,
            scaler,
            reset_each_batch=reset_each_batch,
            use_amp=use_amp,
            progress_bar=progress_bar,
        )
        test_loss, test_acc = evaluate(
            net,
            device,
            test_loader,
            criterion,
            reset_each_batch=reset_each_batch,
            use_amp=use_amp,
            progress_bar=progress_bar,
        )
        scheduler.step()

        if is_main_process(rank, world_size):
            print(f"训练集损失: {train_loss:.4f}, 训练集准确率: {train_acc * 100:.2f}%")
            print(f"测试集损失: {test_loss:.4f}, 测试集准确率: {test_acc * 100:.2f}%\n")
            logging.info(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc * 100:.2f}%")
            logging.info(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc * 100:.2f}%\n")

            gamma_table = None
            if gamma_log_path and (epoch % gamma_log_interval == 0 or epoch == num_epochs - 1):
                model_ref = net.module if hasattr(net, "module") else net
                gamma_table = collect_lbq_parameters(model_ref)
                append_lbq_parameter_log(gamma_log_path, epoch + 1, gamma_table)

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(unwrap_model_for_state_dict(net).state_dict(), best_model_path)
                print(f"保存新的最佳模型，测试集准确率: {best_acc * 100:.2f}%")
                logging.info(f"保存新的最佳模型，测试集准确率: {best_acc * 100:.2f}%")

            print(f"最佳测试集准确率: {best_acc * 100:.2f}%")
            logging.info(f"最佳测试集准确率: {best_acc * 100:.2f}%")
            if wandb_logger and (
                (epoch + 1) % max(1, wandb_log_interval) == 0
                or epoch == start_epoch
                or epoch == num_epochs - 1
            ):
                metrics = {
                    "epoch": epoch + 1,
                    "train/loss": train_loss,
                    "train/accuracy": train_acc,
                    "test/loss": test_loss,
                    "test/accuracy": test_acc,
                    "best/test_accuracy": best_acc,
                    "lr": optimizer.param_groups[0]["lr"],
                }
                if gamma_table is None:
                    model_ref = net.module if hasattr(net, "module") else net
                    gamma_table = collect_lbq_parameters(model_ref)
                if gamma_table:
                    gammas = [row[1] for row in gamma_table]
                    betas = [row[2] for row in gamma_table]
                    alphas = [row[3] for row in gamma_table]
                    lambda_tails = [row[4] for row in gamma_table]
                    metrics.update(
                        {
                            "gamma/mean": float(np.mean(gammas)),
                            "gamma/min": float(np.min(gammas)),
                            "gamma/max": float(np.max(gammas)),
                            "gamma/beta_mean": float(np.mean(betas)),
                            "gamma/alpha_mean": float(np.mean(alphas)),
                            "gamma/lambda_tail_mean": float(np.mean(lambda_tails)),
                        }
                    )
                wandb_logger.log(metrics, step=epoch + 1)

    if is_main_process(rank, world_size):
        print(f"训练结束，最佳测试集准确率为: {best_acc * 100:.2f}%")
        logging.info(f"训练结束，最佳测试集准确率为: {best_acc * 100:.2f}%")


def main_worker(rank=None, world_size=1):
    from parser import args, neuron_kwargs

    set_seed(args.seed, deterministic=args.deterministic, tf32=args.tf32)
    batch_size = args.batch_size
    num_epochs = args.num_epochs
    learning_rate = args.learning_rate
    if args.start_epoch < 0 or args.start_epoch >= num_epochs:
        raise ValueError(f"--start_epoch must be between 0 and {num_epochs - 1}, got {args.start_epoch}")
    if args.warmup_epochs < 0 or args.warmup_epochs >= num_epochs:
        raise ValueError(f"--warmup_epochs must be between 0 and {num_epochs - 1}, got {args.warmup_epochs}")

    example = make_experiment_name(args)
    output_paths = make_training_output_paths(args, example)
    log_dir = output_paths["log_dir"]
    log_path = output_paths["log_path"]
    best_model_path = output_paths["best_model_path"]
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(output_paths["checkpoint_dir"], exist_ok=True)
    if args.distributed:
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        rank, local_rank, world_size = setup()
        learning_rate = learning_rate * world_size
        device = torch.device("cuda", local_rank)

        if is_main_process(rank, world_size):
            for handler in logging.root.handlers[:]:
                logging.root.removeHandler(handler)
            logging.basicConfig(
                filename=log_path,
                level=logging.INFO,
                format='%(asctime)s - %(levelname)s - %(message)s'
            )
            print(f"[INFO] Logging to: {log_path}")
    else:
        device = resolve_non_distributed_device(args)

        for handler in logging.root.handlers[:]:
            logging.root.removeHandler(handler)
        logging.basicConfig(
            filename=log_path,
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        print(f"[INFO] Logging to: {log_path}")

    if is_main_process(rank, world_size):
        write_run_manifest(output_paths["manifest_path"], args, example, output_paths)
        print(f"[INFO] Run directory: {output_paths['run_dir']}")
        print(f"[INFO] Best checkpoint: {best_model_path}")
        print(f"[INFO] Run manifest: {output_paths['manifest_path']}")
        logging.info(f"Experiment name: {example}")
        logging.info(f"Run directory: {output_paths['run_dir']}")
        logging.info(f"Best checkpoint path: {best_model_path}")
        logging.info(f"Run manifest: {output_paths['manifest_path']}")

    logging.info(
        f"dataset: {args.dataset}, architecture:{args.architecture},T:{args.time_steps}, "
        f"optimizer: {args.optimizer}, learning_rate: {learning_rate}, weight_decay: {args.weight_decay}, "
        f"batch_size: {batch_size}, num_epochs: {num_epochs}, warmup_epochs: {args.warmup_epochs}, "
        f"neuron_model: {args.neuron_model}, n_max: {args.n_max}, "
        f"learnable_gamma: {args.learnable_gamma}, learnable_dynamics: {args.learnable_dynamics}, "
        f"beta: {args.beta}, alpha: {args.alpha}, "
        f"gamma_param: {args.gamma_param}, gamma_init_mode: {args.gamma_init_mode}, "
        f"gamma_grad_mode: {args.gamma_grad_mode}, gamma_grad_scale: {args.gamma_grad_scale}, "
        f"lambda_tail_init: {args.lambda_tail_init}, learnable_lambda_tail: {args.learnable_lambda_tail}, "
        f"seed: {args.seed}, deterministic: {args.deterministic}, amp: {args.amp}, "
        f"tf32: {args.tf32}, reset_net_each_batch: {args.reset_net_each_batch}, "
        f"progress_bar: {args.progress_bar}, torch_compile: {args.torch_compile}, "
        f"compile_mode: {args.compile_mode}, device: {device}, gpu_ids: {args.gpu_ids}, "
        f"cuda_visible_devices: {os.environ.get('CUDA_VISIBLE_DEVICES', '')}\n"
    )

    gamma_log_path = args.gamma_log
    gamma_log_interval = max(1, args.gamma_log_interval)
    if gamma_log_path:
        if not os.path.isabs(gamma_log_path):
            gamma_log_path = os.path.join(log_dir, gamma_log_path)
        if is_main_process(rank, world_size):
            os.makedirs(os.path.dirname(gamma_log_path), exist_ok=True)
            open(gamma_log_path, "w").close()
            logging.info(f"Gamma trajectory will be saved to: {gamma_log_path}")

    if args.dataset == "CIFAR10":
        from model.resnet.cifar10 import ResNet20, ResNet19
        CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
        CIFAR10_STD = (0.2470, 0.2435, 0.2616)
        train_event_aug = None
        train_trivial_aug = None
        pin_memory = torch.cuda.is_available()
        num_workers = min(24, max(2, os.cpu_count() // 2))
        train_dataset = datasets.CIFAR10(root=args.data_path, train=True, transform=None, download=False)
        test_dataset  = datasets.CIFAR10(root=args.data_path, train=False, transform=None, download=False)
        mixup_fn = create_mixup(mixup_alpha=0.2, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=10)
        if args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            batch_size = int(batch_size / world_size)
        else:
            train_sampler = None
            test_sampler = None

        train_loader = create_loader(train_dataset, (3, 32, 32), batch_size=batch_size, is_training=True, mean=CIFAR10_MEAN, std=CIFAR10_STD,
                                        pin_memory=pin_memory, num_workers=num_workers, sampler=train_sampler)
        test_loader  = create_loader(test_dataset, (3, 32, 32), batch_size=batch_size, is_training=False, mean=CIFAR10_MEAN, std=CIFAR10_STD,
                                        pin_memory=pin_memory, num_workers=num_workers)
        if args.architecture == 'ResNet19':
            net = SpikingModel(ResNet19(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet20':
            net = SpikingModel(ResNet20(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        else:
            raise ValueError(f"Unsupported architecture for CIFAR10: {args.architecture}")
    
    elif args.dataset == "CIFAR100":
        from model.resnet.cifar100 import ResNet20, ResNet19
        CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
        CIFAR100_STD = (0.2675, 0.2565, 0.2761)
        train_event_aug = None
        train_trivial_aug = None
        pin_memory = torch.cuda.is_available()
        num_workers = min(64, max(2, os.cpu_count() // 2))
        train_dataset = datasets.CIFAR100(root=args.data_path, train=True, transform=None, download=False)
        test_dataset  = datasets.CIFAR100(root=args.data_path, train=False, transform=None, download=False)
        mixup_fn = create_mixup(mixup_alpha=0.2, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=100)
        if args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            batch_size = int(batch_size / world_size)
        else:
            train_sampler = None
            test_sampler = None

        train_loader = create_loader(train_dataset, (3, 32, 32), batch_size=batch_size, is_training=True, mean=CIFAR100_MEAN, std=CIFAR100_STD,
                                        pin_memory=pin_memory, num_workers=num_workers, sampler=train_sampler)
        test_loader  = create_loader(test_dataset, (3, 32, 32), batch_size=batch_size, is_training=False, mean=CIFAR100_MEAN, std=CIFAR100_STD,
                                        pin_memory=pin_memory, num_workers=num_workers, sampler=test_sampler)
        if args.architecture == 'ResNet19':
            net = SpikingModel(ResNet19(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet20':
            net = SpikingModel(ResNet20(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)

        else:
            raise ValueError(f"Unsupported architecture for CIFAR100: {args.architecture}")
    
    elif args.dataset == "IMAGENET1K":
        from model.resnet.imagenet1k import ResNet18, ResNet34
        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD  = (0.229, 0.224, 0.225)
        train_event_aug = None
        train_trivial_aug = None
        pin_memory = torch.cuda.is_available()
        num_workers = min(32, max(2, os.cpu_count() // 2))
        train_dataset = datasets.ImageFolder(
            root=os.path.join(args.data_path, "Imagenet-1k", 'train'),
            transform=None,
        )
        test_dataset = datasets.ImageFolder(
            root=os.path.join(args.data_path, "Imagenet-1k", 'val'),
            transform=None
        )
  
        mixup_fn = create_mixup(mixup_alpha=0.2, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000)
        if args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
            test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            batch_size = int(batch_size / world_size)
        else:
            train_sampler = None
            test_sampler = None

        train_loader = create_loader(train_dataset, (3, 224, 224), batch_size=batch_size, is_training=True, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                                        pin_memory=pin_memory, num_workers=num_workers, sampler=train_sampler)
        test_loader  = create_loader(test_dataset, (3, 224, 224), batch_size=batch_size, is_training=False, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                                        pin_memory=pin_memory, num_workers=num_workers, sampler=test_sampler, resize=True)
        if args.architecture == 'ResNet18':
            net = SpikingModel(ResNet18(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet34':
            net = SpikingModel(ResNet34(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)

        else:
            raise ValueError(f"Unsupported architecture for ImageNet: {args.architecture}")
    elif args.dataset == "CIFAR10DVS":
        from model.resnet.cifar10dvs import ResNet20, ResNet19, ResNet18
        from model.resnet.dvs128 import SevenBWideNet
        num_workers = min(32, max(2, os.cpu_count() // 2))
        
        train_dataset, test_dataset, train_sampler, test_sampler = load_data(args.dataset, args.data_path, args.distributed, time_steps=args.time_steps, world_size=world_size, rank=rank)

        train_event_aug = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5)])
        train_trivial_aug = autoaugment.SNNAugmentWide()
        mixup_fn = create_mixup(mixup_alpha=0.05, cutmix_alpha=1.0, label_smoothing=0.05, num_classes=10)

        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            num_workers=num_workers,
            drop_last=True,
            pin_memory=True,
            sampler=train_sampler,
        )

        test_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=True,
            sampler=test_sampler,
        )

        architecture_key = args.architecture.lower().replace("-", "").replace("_", "")
        if args.architecture == 'ResNet18':
            net = SpikingModel(ResNet18(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet20':
            net = SpikingModel(ResNet20(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif architecture_key in ('7bwidenet', 'sevenbwidenet'):
            net = SpikingModel(SevenBWideNet(num_classes=10), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        else:
            raise ValueError(f"Unsupported architecture for CIFAR10DVS: {args.architecture}")
    elif args.dataset == "DVS128":
        from model.resnet.dvs128 import ResNet20, ResNet19, ResNet18, VGG11, SevenBWideNet
        num_workers = min(32, max(2, os.cpu_count() // 2))
        
        train_dataset, test_dataset, train_sampler, test_sampler = load_data(args.dataset, args.data_path, args.distributed, time_steps=args.time_steps, world_size=world_size, rank=rank)

        train_event_aug = transforms.Compose([transforms.RandomHorizontalFlip(p=0.5)])
        train_trivial_aug = autoaugment.SNNAugmentWide()
        mixup_fn = create_mixup(
            mixup_alpha=0.2,
            cutmix_alpha=0.0,
            label_smoothing=0.1,
            prob=1.0,
            switch_prob=0.0,
            mode='batch',
            num_classes=11,
        )

        train_loader = torch.utils.data.DataLoader(
            dataset=train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            num_workers=num_workers,
            drop_last=True,
            pin_memory=True,
            sampler=train_sampler,
        )

        test_loader = torch.utils.data.DataLoader(
            dataset=test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            drop_last=False,
            pin_memory=True,
            sampler=test_sampler,
        )

        architecture_key = args.architecture.lower().replace("-", "").replace("_", "")
        if args.architecture == 'ResNet18':
            net = SpikingModel(ResNet18(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet20':
            net = SpikingModel(ResNet20(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'ResNet19':
            net = SpikingModel(ResNet19(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif args.architecture == 'VGG11':
            net = SpikingModel(VGG11(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        elif architecture_key in ('7bwidenet', 'sevenbwidenet'):
            net = SpikingModel(SevenBWideNet(), args.time_steps, neuron_kwargs=neuron_kwargs).to(device)
        else:
            raise ValueError(f"Unsupported architecture for DVS128: {args.architecture}")

    net.set_spike_state(True)
    if args.resume:
        resume_path, incompatible = load_resume_checkpoint(
            net,
            args.resume,
            device,
            strict=args.resume_strict,
        )
        if is_main_process(rank, world_size):
            message = f"Loaded resume checkpoint: {resume_path} (strict={args.resume_strict})"
            print(f"[INFO] {message}")
            logging.info(message)
            missing_keys = getattr(incompatible, "missing_keys", [])
            unexpected_keys = getattr(incompatible, "unexpected_keys", [])
            if missing_keys or unexpected_keys:
                detail = (
                    f"Resume checkpoint key mismatch: "
                    f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)}"
                )
                print(f"[WARN] {detail}")
                logging.warning(detail)
                if missing_keys:
                    logging.warning(f"Missing keys sample: {missing_keys[:20]}")
                if unexpected_keys:
                    logging.warning(f"Unexpected keys sample: {unexpected_keys[:20]}")
    if args.start_epoch > 0 and is_main_process(rank, world_size):
        message = f"Starting training loop from Epoch {args.start_epoch + 1}/{num_epochs}"
        print(f"[INFO] {message}")
        logging.info(message)
    if args.distributed:
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
    if args.torch_compile:
        if is_main_process(rank, world_size):
            message = f"Compiling model with torch.compile(mode={args.compile_mode})"
            print(f"[INFO] {message}")
            logging.info(message)
        net = torch.compile(net, mode=args.compile_mode, fullgraph=False)
    if args.distributed:
        net = DDP(net, device_ids=[device.index], find_unused_parameters=True, gradient_as_bucket_view=True, bucket_cap_mb=200)

    criterion = nn.CrossEntropyLoss()
    if args.optimizer == "AdamW":
        optimizer = torch.optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "Adam":
        optimizer = torch.optim.Adam(net.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == "SGD":
        optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    scheduler_last_epoch = args.start_epoch - 1
    if scheduler_last_epoch >= 0:
        for param_group in optimizer.param_groups:
            param_group.setdefault("initial_lr", param_group["lr"])
    if args.warmup_epochs > 0:
        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:
                return float(epoch + 1) / float(args.warmup_epochs)
            cosine_steps = max(1, args.num_epochs - args.warmup_epochs)
            progress = min(1.0, float(epoch - args.warmup_epochs) / float(cosine_steps))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lr_lambda,
            last_epoch=scheduler_last_epoch,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            eta_min=0,
            T_max=args.num_epochs,
            last_epoch=scheduler_last_epoch,
        )
    scaler = GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    wandb_logger = None
    try:
        wandb_logger = init_wandb(args, example, rank, world_size, log_dir, learning_rate)
        wandb_watch_model(wandb_logger, net, args)
        train_loop(
            rank,
            world_size,
            num_epochs=num_epochs,
            net=net,
            train_loader=train_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            aug=train_event_aug,
            trivial_aug=train_trivial_aug,
            mixup_fn=mixup_fn,
            best_model_path=best_model_path,
            train_sampler=train_sampler,
            test_sampler=test_sampler,
            scaler=scaler,
            device=device,
            gamma_log_path=gamma_log_path,
            gamma_log_interval=gamma_log_interval,
            start_epoch=args.start_epoch,
            reset_each_batch=args.reset_net_each_batch,
            use_amp=args.amp,
            progress_bar=args.progress_bar,
            wandb_logger=wandb_logger,
            wandb_log_interval=max(1, args.wandb_log_interval),
        )
        if args.distributed and dist.is_initialized():
            dist.destroy_process_group()
    finally:
        finish_wandb(wandb_logger)
        cleanup()


if __name__ == "__main__":
    main_worker()
