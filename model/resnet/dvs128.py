import math

import torch.nn as nn

from model.resnet.backbone import ResNetBackbone
from model.resnet.basic_layer import BasicBlock


class VGG11(nn.Module):
    def __init__(self, input_c=2, num_classes=11):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(input_c, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes, bias=False)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        if len(x.shape) == 4:
            x = x.view(x.size(0), -1)
        elif len(x.shape) == 5:
            x = x.view(x.size(0), x.size(1), -1)
        return self.fc(x)


class SevenBWideNet(nn.Module):
    """7B-wideNet-style event-frame backbone for DVS Gesture tasks."""

    def __init__(self, input_c=2, num_classes=11):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(input_c, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.blocks64 = nn.Sequential(
            BasicBlock(64, 64),
            BasicBlock(64, 64),
            BasicBlock(64, 64),
            BasicBlock(64, 64),
        )
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.blocks128 = nn.ModuleList(
            [
                BasicBlock(128, 128),
                BasicBlock(128, 128),
                BasicBlock(128, 128),
            ]
        )
        self.pool128 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, num_classes)
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
                module.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data.fill_(1)
                module.bias.data.zero_()
            elif isinstance(module, nn.Linear):
                n = module.weight.size(1)
                module.weight.data.normal_(0, 1.0 / float(n))
                module.bias.data.zero_()

    def forward(self, x):
        x = self.conv1(x)
        temp, x = self.blocks64((x, x))
        x = self.pool1(x)
        temp = self.pool1(temp)

        x = self.conv2(x)
        temp = x
        for block in self.blocks128:
            temp, x = block((temp, x))
            x = self.pool128(x)
            temp = self.pool128(temp)

        x = self.avgpool(x)
        if len(x.shape) == 4:
            x = x.view(x.size(0), -1)
        elif len(x.shape) == 5:
            x = x.view(x.size(0), x.size(1), -1)
        return self.fc(x)


def ResNet18(**kwargs):
    return ResNetBackbone([2, 2, 2], input_c=2, num_classes=11, stem_channels=128, stem="event", **kwargs)


def ResNet19(**kwargs):
    return ResNetBackbone([3, 3, 2], input_c=2, num_classes=11, stem_channels=128, stem="event", **kwargs)


def ResNet20(**kwargs):
    return ResNetBackbone([3, 3, 3], input_c=2, num_classes=11, stem_channels=128, stem="event", **kwargs)
