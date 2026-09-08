# Training protocol

The release configurations encode the final protocol table used by the LBQ manuscript.

| Hyperparameter | ImageNet-1K | CIFAR-10/100 | CIFAR10-DVS | DVS128-Gesture |
|---|---:|---:|---:|---:|
| Maximum burst level | 5 | 5 | 5 | 5 |
| Timesteps | 1 / 2 | 1 / 2 / 4 | 10 | 16 |
| Epochs | 320 | 300 | 300 | 300 |
| Resolution | 224 | 32 | 128 | 128 |
| Batch size per process | 64 | 64 | 64 | 64 |
| Optimizer | SGD | SGD | AdamW | AdamW |
| Base learning rate | 0.1 | 0.025 | 0.001 | 0.001 |
| Schedule | cosine | cosine | cosine | cosine |
| Warmup epochs | 0 | 0 | 10 | 10 |
| Weight decay | 0 | 5e-4 | 0.06 | 0.06 |
| AutoAugment | ImageNet | CIFAR | no | no |
| Cutout | no | 16 / 12 | no | no |
| Mixup | 0.8 | no | 0.5 | 0.5 |
| CutMix | 1.0 | no | no | no |
| Label smoothing | 0.1 | 0 | 0.1 | 0.1 |

All main configurations use seed 42, automatic mixed precision on CUDA, Softplus-parameterized positive gamma, learnable gamma, the original ReLSG-ET surrogate, and `Nmax=5`.

## Important semantics

- `batch_size` is per process. Distributed ImageNet with eight workers therefore has global batch size 512.
- The trainer does not multiply the learning rate by world size.
- CIFAR10-DVS uses the first 90% of each class for training and the remainder for evaluation, matching the upstream experiment loader.
- DVS128-Gesture uses its official train/test split.
- Static-image inputs are repeated over the requested simulation horizon. Event inputs preserve their original temporal frame axis.
- `burst_reset_mode: subtractive` implements `U <- U - alpha * gamma * I(S > 0)`. The compatibility-only multiplicative reset is not used by the supplied main configs.
- The repository intentionally supports only the manuscript's ReLSG-ET and Box-ET surrogates; ReLSG-ET v2 is not part of this release.

## Augmentation implementation

The protocol follows the public LM-HT setup. This release expresses the corresponding CIFAR and ImageNet AutoAugment policies through torchvision and implements the dataset-specific Cutout operation locally. Pinning `torchvision` in `requirements.txt` makes these transforms stable for reproduction.
