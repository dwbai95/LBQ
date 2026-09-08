from model.resnet.backbone import ResNetBackbone


def ResNet19(**kwargs):
    return ResNetBackbone([3, 3, 2], input_c=2, num_classes=11, stem_channels=128, stem="event", **kwargs)


def ResNet20(**kwargs):
    return ResNetBackbone([3, 3, 3], input_c=2, num_classes=11, stem_channels=128, stem="event", **kwargs)
