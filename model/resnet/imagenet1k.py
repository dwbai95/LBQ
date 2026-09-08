from model.resnet.backbone import ResNetBackbone


def ResNet18(**kwargs):
    return ResNetBackbone([2, 2, 2, 2], input_c=3, num_classes=1000, stem_channels=64, stem="imagenet", **kwargs)


def ResNet34(**kwargs):
    return ResNetBackbone([3, 4, 6, 3], input_c=3, num_classes=1000, stem_channels=64, stem="imagenet", **kwargs)
