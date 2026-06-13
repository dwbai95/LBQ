import torch.nn as nn

from model.resnet.basic_layer import BasicBlock
from model.spike_layer import LBQLIFNeuron, SpikingModule, TemporalBatchNorm3d, TimeFlattenedModule


class SpikingBasicBlock(SpikingModule):
    """Time-aware ResNet BasicBlock used by the LBQ SNN backbones."""

    def __init__(self, basic_block: BasicBlock, step=2, neuron_kwargs=None):
        super().__init__()
        neuron_kwargs = neuron_kwargs or {}
        self.step = step
        self.conv1 = TimeFlattenedModule(basic_block.conv1, step=step)
        self.bn1 = TemporalBatchNorm3d(basic_block.bn1, step=step)
        self.relu1 = LBQLIFNeuron(**neuron_kwargs)

        self.conv2 = TimeFlattenedModule(basic_block.conv2, step=step)
        self.bn2 = TemporalBatchNorm3d(basic_block.bn2, step=step)
        if basic_block.downsample is None:
            self.downsample = None
        elif len(basic_block.downsample) == 3:
            self.downsample = nn.Sequential(
                TimeFlattenedModule(basic_block.downsample[0], step=step),
                TimeFlattenedModule(basic_block.downsample[1], step=step),
                TemporalBatchNorm3d(basic_block.downsample[2], step=step),
            )
        else:
            self.downsample = nn.Sequential(
                TimeFlattenedModule(basic_block.downsample[0], step=step),
                TemporalBatchNorm3d(basic_block.downsample[1], step=step),
            )
        self.output_act = LBQLIFNeuron(**neuron_kwargs)
        self.stride = basic_block.stride

    def forward(self, s):
        _, x = s
        x = super().forward(x)
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out = out + residual
        return out, self.output_act(out)


specials = {BasicBlock: SpikingBasicBlock}
