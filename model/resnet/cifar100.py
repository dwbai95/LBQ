from model.resnet.backbone import ResNetBackbone


def ResNet20(**kwargs):
    return ResNetBackbone([3, 3, 3], input_c=3, num_classes=100, stem_channels=128, stem="cifar", **kwargs)


def ResNet19(**kwargs):
    return ResNetBackbone([3, 3, 2], input_c=3, num_classes=100, stem_channels=128, stem="cifar", **kwargs)
