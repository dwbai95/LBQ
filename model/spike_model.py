import torch.nn as nn

from model.spike_block import specials
from model.spike_layer import LBQLIFNeuron, SpikingModule, StepWiseModule, TimeFlattenedModule


class SpikingModel(SpikingModule):
    """Wrap an ANN backbone with time-aware modules and LBQ neurons."""

    def __init__(self, model: nn.Module, time_steps=2, neuron_kwargs=None):
        super().__init__()
        self.model = model
        self.step = time_steps
        self.neuron_kwargs = neuron_kwargs or {}
        self.replace_with_spiking_modules(self.model, step=time_steps)

    def replace_with_spiking_modules(self, module: nn.Module, step=2):
        for name, child_module in module.named_children():
            if type(child_module) in specials:
                setattr(module, name, specials[type(child_module)](child_module, step=step, neuron_kwargs=self.neuron_kwargs))
            elif isinstance(child_module, nn.Sequential):
                self.replace_with_spiking_modules(child_module, step=step)
            elif isinstance(child_module, nn.Conv2d):
                setattr(module, name, TimeFlattenedModule(child_module, step=step))
            elif isinstance(child_module, nn.Linear):
                setattr(module, name, TimeFlattenedModule(child_module, step=step))
            elif isinstance(child_module, (nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.AdaptiveMaxPool2d, nn.MaxPool2d)):
                setattr(module, name, TimeFlattenedModule(child_module, step=step))
            elif isinstance(child_module, (nn.ReLU, nn.ReLU6)):
                setattr(module, name, LBQLIFNeuron(**self.neuron_kwargs))
            elif isinstance(child_module, nn.BatchNorm2d):
                setattr(module, name, StepWiseModule(child_module, step=step))
            else:
                self.replace_with_spiking_modules(child_module, step=step)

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
        for module in self.model.modules():
            if isinstance(module, SpikingModule):
                module.set_spike_state(use_spike)
