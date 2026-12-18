"""Standard CNN backbones shared across FL algorithm experiments."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class SimpleCNN(nn.Module):
    """LeNet-style 2-conv CNN for 32x32 RGB image classification (e.g., CIFAR-10)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class ContrastiveCNN(nn.Module):
    """CNN with BatchNorm and projection head returning ``(logits, projection)``."""

    def __init__(self, num_classes: int = 10, proj_dim: int = 128) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 256)
        self.proj_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim),
        )
        self.fc2 = nn.Linear(proj_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = x.view(-1, 64 * 8 * 8)
        h = F.relu(self.fc1(x))
        z = self.proj_head(h)
        logits = self.fc2(z)
        return logits, z


class ConvBlock(nn.Module):
    """Standard Conv2d -> BatchNorm2d -> ReLU -> optional MaxPool2d block."""

    def __init__(self, in_channels: int, out_channels: int, pool: bool = False) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2, 2) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn(self.conv(x)))
        if self.pool is not None:
            x = self.pool(x)
        return x


class SplitLayerCNN(nn.Module):
    """6-conv-layer CNN with separable ``layer0..layer5`` and ``classifier``."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.layer0 = ConvBlock(3, 32, pool=False)
        self.layer1 = ConvBlock(32, 64, pool=True)
        self.layer2 = ConvBlock(64, 128, pool=False)
        self.layer3 = ConvBlock(128, 128, pool=True)
        self.layer4 = ConvBlock(128, 256, pool=False)
        self.layer5 = ConvBlock(256, 256, pool=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class _BasicBlock20(nn.Module):
    """Standard CIFAR ResNet-20 basic residual block."""

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet20(nn.Module):
    """CIFAR-10 ResNet-20 (He et al., 2016) with 3x3 stem (~0.27M params)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, 3, stride=1)
        self.layer2 = self._make_layer(32, 3, stride=2)
        self.layer3 = self._make_layer(64, 3, stride=2)
        self.linear = nn.Linear(64, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_BasicBlock20(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        return self.linear(out)


class ResNet18CIFAR(nn.Module):
    """CIFAR-10 adapted ResNet-18 (3x3 stride-1 conv1, no maxpool, ~11.17M params)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        backbone = resnet18(weights=None, num_classes=num_classes)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        self.model = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "simplecnn": SimpleCNN,
    "splitcnn": SplitLayerCNN,
    "resnet20": ResNet20,
    "resnet18": ResNet18CIFAR,
    "contrastivecnn": ContrastiveCNN,
}


class BoundModelFactory:
    """Zero-arg callable returning a fresh `model_cls(num_classes=num_classes)` instance."""

    def __init__(self, base_cls: type[nn.Module], num_classes: int = 10) -> None:
        self.base_cls = base_cls
        self.num_classes = int(num_classes)
        self.__name__ = f"{base_cls.__name__}(C={self.num_classes})"

    def __call__(self) -> nn.Module:
        return self.base_cls(num_classes=self.num_classes)


def get_model_class(name: str = "simplecnn", num_classes: int | None = None) -> Any:
    """Resolve model class by case-insensitive key in ``MODEL_REGISTRY``.

    When ``num_classes`` is provided and ``!= 10``, returns a ``BoundModelFactory`` callable so
    existing ``model_cls()`` call sites automatically build a ``num_classes``-way classifier head.
    """
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    cls = MODEL_REGISTRY[key]
    if num_classes is not None and int(num_classes) != 10:
        return BoundModelFactory(cls, num_classes=int(num_classes))
    return cls


def build_model(name: str = "simplecnn", num_classes: int = 10) -> nn.Module:
    """Instantiate ``name`` from ``MODEL_REGISTRY`` with ``num_classes`` output logits."""
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    return MODEL_REGISTRY[key](num_classes=int(num_classes))
