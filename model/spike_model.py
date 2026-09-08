"""Convert a conventional image backbone into its time-stepped SNN form."""

from __future__ import annotations

import torch
import torch.nn as nn

from model.spike_block import specials
from model.spike_layer import LIFAct, SpikeConv, SpikeModule, SpikePool

class SpikeModel(SpikeModule):
    """Wrap an image backbone with time-aware operators and LBQ neurons."""

    def __init__(self, model: nn.Module, time_steps: int = 2, neuron_kwargs: dict | None = None):
        super().__init__()
        self.model = model
        self.step = int(time_steps)
        self.neuron_kwargs = dict(neuron_kwargs or {})
        self.spike_module_refactor(self.model, step=time_steps)

    def spike_module_refactor(self, module: nn.Module, step=2):
        """Recursively replace spatial modules with time-aware counterparts."""
        for name, child_module in module.named_children():
            if type(child_module) in specials:
                setattr(
                    module,
                    name,
                    specials[type(child_module)](
                        child_module,
                        step=step,
                        neuron_kwargs=self.neuron_kwargs,
                    ),
                )

            elif isinstance(child_module, nn.Sequential):
                self.spike_module_refactor(child_module, step=step)

            elif isinstance(child_module, nn.Conv2d):
                setattr(module, name, SpikePool(child_module, step=step))

            elif isinstance(child_module, nn.Linear):
                setattr(module, name, SpikeConv(child_module, step=step))

            elif isinstance(child_module, (nn.AdaptiveAvgPool2d, nn.AvgPool2d)):
                setattr(module, name, SpikePool(child_module, step=step))

            elif isinstance(child_module, (nn.AdaptiveMaxPool2d, nn.MaxPool2d)):
                setattr(module, name, SpikePool(child_module, step=step))

            elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                setattr(module, name, LIFAct(**self.neuron_kwargs))
            elif isinstance(child_module, nn.BatchNorm2d):
                setattr(module, name, SpikeConv(child_module, step=step))
            else:
                self.spike_module_refactor(child_module, step=step)

    def forward(self, input):
        if len(input.shape) == 4:
            input = input.repeat(self.step, 1, 1, 1, 1)
        else:
            input = input.permute([1, 0, 2, 3, 4])
        out = self.model(input)
        if len(out.shape) == 3:
            out = out.mean([0])
        return out

    def set_spike_state(self, use_spike=True):
        self._spiking = use_spike
        for m in self.model.modules():
            if isinstance(m, SpikeModule):
                m.set_spike_state(use_spike)
