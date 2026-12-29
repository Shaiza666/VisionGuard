"""Frozen ResNet feature maps. ResNet-18 is the default backbone."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    ResNet18_Weights,
    Wide_ResNet50_2_Weights,
    resnet18,
    wide_resnet50_2,
)


class _Layer23Extractor(nn.Module):
    """layer2 and layer3 maps. Parameters stay frozen and the module stays in eval."""

    def __init__(self, network: nn.Module, weights_name: str) -> None:
        super().__init__()
        self.weights_name = weights_name
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.layer3 = network.layer3
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "_Layer23Extractor":
        return super().train(False)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.layer1(self.stem(images))
        layer2 = self.layer2(hidden)
        layer3 = self.layer3(layer2)
        return {"layer2": layer2, "layer3": layer3}


class ResNet18Extractor(_Layer23Extractor):
    """Return layer2 and layer3 maps. Parameters stay frozen."""

    def __init__(self, weights: str) -> None:
        super().__init__(*_load_network(resnet18, ResNet18_Weights.IMAGENET1K_V1, weights))


class WideResNet50Extractor(_Layer23Extractor):
    """WideResNet-50-2 layer2 and layer3 maps. Parameters stay frozen.

    Output widths match ResNet-50: layer2 has 512 channels and layer3 has
    1024. The wide residual blocks use a wider 3x3 convolution inside the
    bottleneck. The forward path is the same layer2-plus-layer3 read used
    for ResNet-18.
    """

    def __init__(self, weights: str) -> None:
        super().__init__(
            *_load_network(wide_resnet50_2, Wide_ResNet50_2_Weights.IMAGENET1K_V1, weights)
        )


def build_extractor(backbone: str, weights: str) -> _Layer23Extractor:
    if backbone == "resnet18":
        return ResNet18Extractor(weights)
    if backbone == "wide_resnet50_2":
        return WideResNet50Extractor(weights)
    raise ValueError("backbone must be 'resnet18' or 'wide_resnet50_2'.")


def _load_network(builder, imagenet_weights, weights: str):
    if weights == "none":
        return builder(weights=None), "none"
    if weights == "imagenet":
        return builder(weights=imagenet_weights), imagenet_weights.name
    raise ValueError("weights must be 'imagenet' or 'none'.")
