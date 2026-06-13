import argparse
import json
import os
import sys
import torch


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("yes", "true", "t", "1", "y"):
        return True
    if value in ("no", "false", "f", "0", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def _coerce_scalar(value):
    value = value.strip()
    if not value:
        return ""
    lower_value = value.lower()
    if lower_value in ("true", "yes", "on"):
        return True
    if lower_value in ("false", "no", "off"):
        return False
    if lower_value in ("null", "none"):
        return None
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _load_simple_yaml(path):
    config = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                raise ValueError(f"Unsupported config line {line_no} in {path}: {raw_line.rstrip()}")
            key, value = line.split(":", 1)
            config[key.strip()] = _coerce_scalar(value.split("#", 1)[0])
    return config


def _load_config_file(config_path):
    if not config_path:
        return {}

    candidate = os.path.expanduser(config_path)
    if not os.path.isabs(candidate):
        cwd_candidate = os.path.abspath(candidate)
        file_candidate = os.path.join(os.path.dirname(__file__), candidate)
        candidate = cwd_candidate if os.path.isfile(cwd_candidate) else file_candidate
    candidate = os.path.abspath(candidate)

    if not os.path.isfile(candidate):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    ext = os.path.splitext(candidate)[1].lower()
    if ext == ".json":
        with open(candidate, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    else:
        try:
            import yaml

            with open(candidate, "r", encoding="utf-8") as handle:
                config = yaml.safe_load(handle)
        except ModuleNotFoundError:
            config = _load_simple_yaml(candidate)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise TypeError(f"Config file must contain a mapping/object: {candidate}")
    return config


def _flatten_config(config):
    flat = {}
    for key, value in config.items():
        key = str(key).strip().lstrip("-").replace("-", "_")
        if key == "wandb" and isinstance(value, dict):
            for nested_key, nested_value in value.items():
                flat[f"wandb_{str(nested_key).strip().lstrip('-').replace('-', '_')}"] = nested_value
        else:
            flat[key] = value
    return flat


def _normalize_gpu_ids(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        parts = value
    else:
        parts = str(value).split(",")
    return ",".join(str(part).strip() for part in parts if str(part).strip())


def _should_reject_unknown_args():
    return os.path.basename(sys.argv[0]) == "main.py"


def _unknown_args_message(unknown_args):
    message = f"Unknown argument(s): {' '.join(unknown_args)}"
    if "--conifg" in unknown_args:
        message += "\nDid you mean --config?"
    return message


def _add_training_arguments(parser):
    parser.add_argument('--dataset', type=str, default="CIFAR10", help='Dataset: CIFAR10, CIFAR100, IMAGENET1K, CIFAR10DVS, DVS128.')
    parser.add_argument('--time_steps', type=int, default=2, help='Simulation timesteps T.')
    parser.add_argument('--architecture', type=str, default='ResNet20', help='Backbone: ResNet34, ResNet20, ResNet19, ResNet18, VGG11, 7B-wideNet.')

    parser.add_argument('--neuron_model', '--neuron-model', type=str, default='LBQ', choices=['Binary', 'Ternary', 'LBQ'], help='Spike coding model.')
    parser.add_argument('--n_max', '--n-max', type=int, default=20, help='Maximum burst level N_max.')
    parser.add_argument('--learnable_gamma', '--learnable-gamma', type=str2bool, nargs='?', const=True, default=True, help='Learn the LBQ quantization step gamma.')
    parser.add_argument('--learnable_dynamics', '--learnable-dynamics', type=str2bool, nargs='?', const=True, default=True, help='Learn LIF beta and soft-reset alpha.')
    parser.add_argument('--beta', type=float, default=0.85, help='LIF membrane decay beta.')
    parser.add_argument('--alpha', type=float, default=0.85, help='Soft-reset factor alpha applied when S[t] > 0.')
    parser.add_argument('--gamma_init', '--gamma-init', type=float, default=0.5, help='Initial or fixed LBQ quantization step gamma.')
    parser.add_argument('--gamma_init_mode', '--gamma-init-mode', type=str, default='manual', choices=['manual', 'lsq_first_batch'], help='Gamma initialization. lsq_first_batch uses 2*mean(abs(U))/sqrt(N_max) on the first forward batch.')
    parser.add_argument('--gamma_param', '--gamma-param', type=str, default='softplus', choices=['softplus'], help='Positive gamma parameterization gamma=Softplus(rho)+epsilon.')
    parser.add_argument('--surrogate', type=str, default='relsg_et', choices=['relsg_et', 'box_et'], help='Burst surrogate: ReLSG-ET or Box-ET.')
    parser.add_argument('--level_quantizer', '--level-quantizer', type=str, default='floor', choices=['floor', 'round'], help='Integer burst-level quantizer.')
    parser.add_argument('--gamma_grad_mode', '--gamma-grad-mode', type=str, default='full', choices=['full', 'active', 'none'], help='Gradient rule for learnable gamma in the LBQ STE.')
    parser.add_argument('--gamma_grad_scale', '--gamma-grad-scale', type=str, default='none', choices=['none', 'lsq'], help='Optional LSQ-style gradient scale for gamma.')
    parser.add_argument('--lambda_tail_init', '--lambda-tail-init', type=float, default=1.0, help='Initial ReLSG-ET tail coefficient lambda_tail.')
    parser.add_argument('--learnable_lambda_tail', '--learnable-lambda-tail', type=str2bool, nargs='?', const=True, default=True, help='Learn lambda_tail through eta_tail.')

    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training (should be divisible by num_gpus * 2 for mixup)')
    parser.add_argument('--num_epochs', type=int, default=200, help='Number of epochs to train the model')
    parser.add_argument('--learning_rate', type=float, default=1e-1, help='Learning rate for optimizer')
    parser.add_argument('--warmup_epochs', '--warmup-epochs', type=int, default=0, help='Number of warmup epochs before cosine decay')
    parser.add_argument('--weight_decay', '--weight-decay', type=float, default=1e-4, help='Optimizer weight decay')
    parser.add_argument('--optimizer', type=str, default="SGD", help='Used optimizer for training: AdamW, SGD')
    parser.add_argument('--distributed', type=str2bool, nargs='?', const=True, default=False, help='Whether training is distributed.')
    parser.add_argument('--seed', type=int, default=2025, help='Random seed.')
    parser.add_argument('--deterministic', type=str2bool, nargs='?', const=True, default=True, help='Use deterministic cuDNN settings. Set False for faster training.')
    parser.add_argument('--amp', type=str2bool, nargs='?', const=True, default=True, help='Use CUDA automatic mixed precision.')
    parser.add_argument('--tf32', type=str2bool, nargs='?', const=True, default=False, help='Allow TF32 matmul/cuDNN kernels on Ampere+ GPUs for speed.')
    parser.add_argument('--reset_net_each_batch', type=str2bool, nargs='?', const=True, default=True, help='Call spikingjelly functional.reset_net before every train/eval batch.')
    parser.add_argument('--progress_bar', type=str2bool, nargs='?', const=True, default=True, help='Show tqdm progress bars.')
    parser.add_argument('--torch_compile', '--torch-compile', type=str2bool, nargs='?', const=True, default=False, help='Compile the model with torch.compile/Inductor. This uses Triton for many generated CUDA kernels.')
    parser.add_argument('--compile_mode', '--compile-mode', type=str, default='reduce-overhead', choices=['default', 'reduce-overhead', 'max-autotune'], help='torch.compile mode.')
    parser.add_argument('--master_path', type=str, default=".", help='Root path for run outputs.')
    parser.add_argument('--output_layout', '--output-layout', type=str, default='classified', choices=['classified', 'flat'], help='Training output layout. classified writes runs/<dataset>/<arch>/<variant>/<run_name>/; flat keeps legacy log/ and model_save/.')
    parser.add_argument('--run_name', '--run-name', type=str, default='', help='Optional explicit run directory/name. Defaults to an auto-generated variant-aware name.')
    parser.add_argument('--run_tag', '--run-tag', type=str, default='', help='Optional suffix appended to the auto-generated run name.')
    parser.add_argument('--data_path', type=str, default="/root/workspace/dataset/vision", help='the dataset path')
    parser.add_argument('--device', type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help='device')
    parser.add_argument('--gpu_ids', '--gpu-ids', type=str, default='', help='Comma-separated physical GPU ids, e.g. "0" or "0,1,2,3". Empty keeps the current CUDA visibility.')
    parser.add_argument('--resume', type=str, default="", help='Optional checkpoint path to load model weights before training')
    parser.add_argument('--resume_strict', '--resume-strict', type=str2bool, nargs='?', const=True, default=True, help='Whether checkpoint keys must exactly match the model')
    parser.add_argument('--start_epoch', '--start-epoch', type=int, default=0, help='Epoch index to start from after loading --resume, e.g. 7 continues with Epoch 8')
    parser.add_argument('--gamma_log', type=str, default="", help='Optional jsonl path to save gamma trajectory per epoch')
    parser.add_argument('--gamma_log_interval', type=int, default=1, help='Epoch interval for gamma logging')
    parser.add_argument('--wandb', type=str2bool, nargs='?', const=True, default=False, help='Enable Weights & Biases logging on rank 0.')
    parser.add_argument('--wandb_project', '--wandb-project', type=str, default='lbq-snn', help='Weights & Biases project name.')
    parser.add_argument('--wandb_entity', '--wandb-entity', type=str, default='', help='Optional Weights & Biases entity/team.')
    parser.add_argument('--wandb_run_name', '--wandb-run-name', type=str, default='', help='Optional Weights & Biases run name. Defaults to experiment name.')
    parser.add_argument('--wandb_group', '--wandb-group', type=str, default='', help='Optional Weights & Biases group.')
    parser.add_argument('--wandb_tags', '--wandb-tags', type=str, default='', help='Comma-separated Weights & Biases tags.')
    parser.add_argument('--wandb_mode', '--wandb-mode', type=str, default='', choices=['', 'online', 'offline', 'disabled'], help='Weights & Biases mode. Empty keeps wandb default/env.')
    parser.add_argument('--wandb_dir', '--wandb-dir', type=str, default='', help='Directory for local wandb files.')
    parser.add_argument('--wandb_resume', '--wandb-resume', type=str, default='allow', help='Weights & Biases resume policy.')
    parser.add_argument('--wandb_id', '--wandb-id', type=str, default='', help='Optional stable Weights & Biases run id for resume.')
    parser.add_argument('--wandb_watch', '--wandb-watch', type=str2bool, nargs='?', const=True, default=False, help='Watch model gradients/parameters in wandb.')
    parser.add_argument('--wandb_watch_log', '--wandb-watch-log', type=str, default='gradients', choices=['gradients', 'parameters', 'all'], help='wandb.watch log mode.')
    parser.add_argument('--wandb_log_interval', '--wandb-log-interval', type=int, default=1, help='Epoch interval for wandb metric logging.')
    parser.add_argument("--local_rank", type=int, default=0, help="自动由 torchrun 注入")


config_parser = argparse.ArgumentParser(add_help=False)
config_parser.add_argument('--config', type=str, default='', help='Path to a YAML/JSON training config. CLI arguments override config values.')
config_args, _ = config_parser.parse_known_args()

parser = argparse.ArgumentParser(
    description="Hyperparameter management for LBQ SNN training",
    parents=[config_parser],
)
_add_training_arguments(parser)

config_defaults = _flatten_config(_load_config_file(config_args.config))
valid_dests = {action.dest for action in parser._actions}
unknown_config_keys = sorted(set(config_defaults) - valid_dests)
if unknown_config_keys:
    raise ValueError(f"Unknown keys in config {config_args.config}: {', '.join(unknown_config_keys)}")
parser.set_defaults(**config_defaults)

args, unknown_args = parser.parse_known_args()
if unknown_args and _should_reject_unknown_args():
    parser.error(_unknown_args_message(unknown_args))
args.gpu_ids = _normalize_gpu_ids(args.gpu_ids)

if args.gamma_init <= 0:
    args.gamma_init = 1.0
    
neuron_kwargs = {
    'neuron_model': args.neuron_model,
    'n_max': args.n_max,
    'learnable_gamma': args.learnable_gamma,
    'learnable_dynamics': args.learnable_dynamics,
    'beta': args.beta,
    'alpha': args.alpha,
    'gamma_init': args.gamma_init,
    'gamma_init_mode': args.gamma_init_mode,
    'gamma_param': args.gamma_param,
    'surrogate': args.surrogate,
    'level_quantizer': args.level_quantizer,
    'gamma_grad_mode': args.gamma_grad_mode,
    'gamma_grad_scale': args.gamma_grad_scale,
    'lambda_tail_init': args.lambda_tail_init,
    'learnable_lambda_tail': args.learnable_lambda_tail,
}
