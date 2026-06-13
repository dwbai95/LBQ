# Learnable Burst Quantization Reproduction

This is a cleaned reproduction project for the main Learnable Burst Quantization (LBQ) experiments.
It keeps the training entry point, model code, distributed launcher, and one main config per dataset.

## Contents

- `main.py`: training entry point.
- `configs/`: main experiment configs.
- `model/`: LBQ neuron, time-aware SNN wrapper, and ResNet backbones.
- `run_distributed.sh`: torchrun helper for multi-GPU training.

Removed from the original research workspace: ablation configs, analysis scripts, figure generation, energy estimation, logs, checkpoints, cached files, historical runs, and cleanup archives.

The code follows the paper terminology: `neuron_model: LBQ`, `n_max` for the maximum burst level, `gamma_init` for the quantization step initialization, `alpha` for soft reset, and `lambda_tail_init` for the ReLSG-ET tail coefficient.

## Main Configs

```text
configs/cifar10_resnet20.yaml
configs/cifar100_resnet20.yaml
configs/imagenet1k_resnet34.yaml
configs/cifar10dvs_resnet20.yaml
configs/dvs128_resnet19.yaml
```

## Single-Process Training

Run commands from this directory:

```bash
python main.py --config configs/cifar10_resnet20.yaml
python main.py --config configs/cifar100_resnet20.yaml
python main.py --config configs/imagenet1k_resnet34.yaml
python main.py --config configs/cifar10dvs_resnet20.yaml
python main.py --config configs/dvs128_resnet19.yaml
```

Override dataset and GPU paths as needed:

```bash
python main.py --config configs/cifar10_resnet20.yaml \
  --data_path /root/workspace/dataset/vision \
  --device cuda:0
```

## Distributed Training

Set `gpu_ids` in the config or pass it on the command line:

```bash
./run_distributed.sh --config configs/cifar10_resnet20.yaml --gpu_ids 0,1,2,3
./run_distributed.sh 4 --config configs/imagenet1k_resnet34.yaml --gpu_ids 0,1,2,3
```

Outputs are written to:

```text
runs/<dataset>/<architecture>/<variant>/<run_name>/
  checkpoints/best.pth
  logs/train.log
  run_manifest.json
```

For the main method, the variant directory is named like `lbq_relsg_et`. Fixed-step burst baselines are named like `fixed_burst_relsg_et`.

Weights & Biases is disabled by default in the cleaned configs. Enable it with `--wandb True --wandb_mode online` if needed.

## Expected Dependencies

The training code expects PyTorch, torchvision, timm, spikingjelly, tqdm, numpy, and optionally PyYAML and wandb.
