# Learnable Burst Quantization

Official training code for **Learnable Burst Quantization for Expressive and Efficient Spiking Neural Networks**.

LBQ learns a positive, layer-wise membrane-to-burst quantization step, `gamma`, so a short-timestep SNN can adapt its discrete response levels to each layer. This release contains the paper's original ReLSG-ET surrogate and the Box-ET ablation baseline. It does not include ReLSG-ET v2.

## What is included

- A single training entry point for CIFAR-10, CIFAR-100, ImageNet-1K, CIFAR10-DVS, and DVS128-Gesture.
- The latest LBQ neuron implementation, including positive Softplus gamma, learnable tail strength, and the paper-aligned subtractive burst reset.
- One paper-protocol configuration per dataset.
- Single-GPU/CPU and `torchrun` distributed training.
- Atomic last/best checkpoints, exact effective-config capture, resume validation, and synthetic smoke tests.
- Unit tests for LBQ forward states, reset behavior, gamma gradients, and ReLSG-ET.

Research-only artifacts are intentionally excluded: checkpoints, datasets, logs, generated figures, energy reports, private experiment harnesses, and historical/superseded runs.

## Installation

Python 3.11 is recommended. Install a PyTorch build appropriate for your CUDA driver, then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` match the environment used to validate this release. CPU-only users may replace the PyTorch packages with the corresponding CPU wheels.

## Data layout

`data_path` may be changed in a YAML file or with `--data-path`.

```text
data/
├── cifar-10-batches-py/       # torchvision CIFAR-10 layout
├── cifar-100-python/          # torchvision CIFAR-100 layout
├── Imagenet-1k/
│   ├── train/<class>/*.JPEG
│   └── val/<class>/*.JPEG
├── CIFAR10DVS/                # SpikingJelly cache/source layout
└── DVS128Gesture/             # SpikingJelly cache/source layout
```

For CIFAR-10/100 only, add `download: true` to the config if torchvision should download the dataset. Event datasets are prepared by SpikingJelly on first use.

## Training

Run the paper's main `T=2`, `Nmax=5` static experiments:

```bash
python main.py --config configs/cifar10_resnet20.yaml --data-path /path/to/data
python main.py --config configs/cifar100_resnet20.yaml --data-path /path/to/data
python main.py --config configs/imagenet1k_resnet34.yaml --data-path /path/to/Imagenet-1k
```

Run the event-driven experiments:

```bash
python main.py --config configs/cifar10dvs_resnet20.yaml --data-path /path/to/data
python main.py --config configs/dvs128_resnet19.yaml --data-path /path/to/data
```

The CIFAR experiments reported at `T=1/2/4` use the same protocol. Override only the timestep when reproducing the other rows:

```bash
python main.py --config configs/cifar10_resnet20.yaml --time-steps 1
python main.py --config configs/cifar10_resnet20.yaml --time-steps 4
```

Likewise, the ImageNet results use `T=1/2`:

```bash
python main.py --config configs/imagenet1k_resnet34.yaml --time-steps 1
```

### Distributed training

`batch_size` is the per-process batch size, matching the public LM-HT implementation used by the paper protocol. For example, eight ImageNet workers use a global batch size of `8 x 64 = 512` without implicit learning-rate scaling.

```bash
./run_distributed.sh configs/imagenet1k_resnet34.yaml 0,1,2,3,4,5,6,7 \
  --data-path /path/to/Imagenet-1k
```

You can also call `torchrun` directly:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc-per-node=4 main.py \
  --config configs/cifar10_resnet20.yaml --data-path /path/to/data
```

### Smoke test

The smoke test uses synthetic inputs, processes one train and validation batch, and never touches a real dataset:

```bash
python main.py --config configs/cifar10_resnet20.yaml \
  --device cpu --batch-size 2 --smoke-test
```

## Outputs and resume

Runs are written below `output_dir`:

```text
outputs/runs/<run_name>/
├── checkpoint_best.pth
├── checkpoint_last.pth
├── config_effective.json
└── history.json
```

Resume with the same configuration:

```bash
python main.py --config configs/cifar10_resnet20.yaml \
  --resume outputs/runs/cifar10_resnet20_t2_n5_relsg_et_seed42/checkpoint_last.pth
```

The loader rejects a checkpoint if the effective training configuration differs.

## Configuration terminology

| Config field | Meaning |
|---|---|
| `n_max` | Maximum emitted burst level, `Nmax` |
| `gamma_init` | Initial positive quantization step |
| `learnable_gamma` | Learn one gamma per spiking layer |
| `alpha` | Spike-triggered soft-reset coefficient |
| `lambda_tail_init` | ReLSG-ET exponential-tail strength |
| `learnable_lambda_tail` | Learn the tail strength per layer |
| `burst_reset_mode` | `subtractive` is the paper equation; `legacy_multiplicative` is compatibility-only |

See [docs/TRAINING_PROTOCOL.md](docs/TRAINING_PROTOCOL.md) for the complete protocol table and implementation notes.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Citation

```bibtex
@article{bai2026lbq,
  title   = {Learnable Burst Quantization for Expressive and Efficient Spiking Neural Networks},
  author  = {Bai, Dewei and Peng, Hongxiang and Mei, Jiajun and Reng, Yang and Qu, Hong and Xia, Dawen},
  year    = {2026}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
