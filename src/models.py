"""CIFAR-10 ResNet-18 architecture, normalization, and determinism utilities.

Implements ResNet-18 (He et al., 2016) with a 3x3 stride-1 stem convolution
and no max-pooling, matching the common setup of Graded Assignment 3.
"""

from __future__ import annotations

import os
import random
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CIFAR10_MEAN, CIFAR10_STD, NUM_CLASSES


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Non-negative integer random seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_cifar10(x: torch.Tensor) -> torch.Tensor:
    """Apply channel-wise CIFAR-10 normalization differentiably.

    Triggers are always inserted in ``[0, 1]`` pixel space before calling this
    function so gradients flow smoothly into learnable triggers and masks.

    Args:
        x: Tensor of shape ``(3, H, W)`` or ``(N, 3, H, W)`` in ``[0, 1]``.

    Returns:
        Normalized tensor with the same shape, dtype, and device as ``x``.
    """
    mean = x.new_tensor(CIFAR10_MEAN)
    std = x.new_tensor(CIFAR10_STD)
    if x.ndim == 3:
        return (x - mean[:, None, None]) / std[:, None, None]
    if x.ndim == 4:
        return (x - mean[None, :, None, None]) / std[None, :, None, None]
    raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(x.shape)}")


class BasicBlock(nn.Module):
    """Standard ResNet BasicBlock with two 3x3 convolutions."""

    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        """Initialize a BasicBlock.

        Args:
            in_planes: Number of input feature channels.
            planes: Number of output feature channels.
            stride: Spatial stride of the first 3x3 convolution.
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the residual block.

        Args:
            x: Feature tensor of shape ``(N, in_planes, H, W)``.

        Returns:
            Output tensor of shape ``(N, planes, H', W')``.
        """
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class ResNet18CIFAR(nn.Module):
    """ResNet-18 with a CIFAR-style 3x3 stride-1 stem and no max-pooling.

    Produces 10-class logits on 32x32 CIFAR-10 inputs (~11.17M parameters).
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        """Initialize CIFAR-10 ResNet-18.

        Args:
            num_classes: Number of output classes (10 for CIFAR-10).
        """
        super().__init__()
        self.in_planes = 64

        # CIFAR-style stem: 3x3 conv, stride 1, padding 1, NO max-pooling
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        """Build a ResNet stage consisting of ``num_blocks`` BasicBlocks."""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        """Apply Kaiming initialization to convolutions and unit weights to BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """Compute class logits (and optionally penultimate features).

        Args:
            x: Normalized input images of shape ``(N, 3, 32, 32)``.
            return_features: If True, return ``(logits, features)`` where
                ``features`` has shape ``(N, 512)``.

        Returns:
            Logits of shape ``(N, num_classes)``, or ``(logits, features)``.
        """
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        feat = torch.flatten(self.avgpool(out), 1)
        logits = self.fc(feat)
        if return_features:
            return logits, feat
        return logits


def build_resnet18(num_classes: int = NUM_CLASSES, seed: int | None = None) -> ResNet18CIFAR:
    """Construct a CIFAR-style ResNet-18, optionally from a fixed RNG seed.

    Args:
        num_classes: Number of output classes.
        seed: Optional seed applied immediately before instantiating the model.

    Returns:
        Initialized ``ResNet18CIFAR`` instance.
    """
    if seed is not None:
        seed_everything(seed)
    return ResNet18CIFAR(num_classes=num_classes)
