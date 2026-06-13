import math

import torch.nn as nn

from model.resnet.basic_layer import BasicBlock


class ResNetBackbone(nn.Module):
    def __init__(self, layers, input_c, num_classes, stem_channels=128, stem="cifar"):
        super().__init__()
        self.inplanes = stem_channels
        self.stem = self._make_stem(input_c, stem_channels, stem)

        planes = stem_channels
        self.layer1 = self._make_layer(BasicBlock, planes, layers[0])
        self.layer2 = self._make_layer(BasicBlock, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(BasicBlock, planes * 4, layers[2], stride=2)
        self.layer4 = None
        if len(layers) == 4:
            self.layer4 = self._make_layer(BasicBlock, planes * 8, layers[3], stride=2)
            fc_channels = planes * 8 * BasicBlock.expansion
        else:
            fc_channels = planes * 4 * BasicBlock.expansion

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(fc_channels, num_classes)
        self._init_weights()

    @staticmethod
    def _make_stem(input_c, channels, stem):
        if stem == "imagenet":
            return nn.Sequential(
                nn.Conv2d(input_c, channels, kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        if stem == "event":
            return nn.Sequential(
                nn.Conv2d(input_c, channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            )
        if stem == "cifar":
            return nn.Sequential(
                nn.Conv2d(input_c, channels, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
            )
        raise ValueError(f"Unknown ResNet stem: {stem}")

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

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
        x = self.stem(x)
        temp, x = self.layer1((x, x))
        temp, x = self.layer2((temp, x))
        temp, x = self.layer3((temp, x))
        if self.layer4 is not None:
            temp, x = self.layer4((temp, x))

        x = self.avgpool(x)
        if len(x.shape) == 4:
            x = x.view(x.size(0), -1)
        elif len(x.shape) == 5:
            x = x.view(x.size(0), x.size(1), -1)
        return self.fc(x)
