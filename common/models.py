"""Standard CNN backbones shared across FL algorithm experiments."""

import torch
import torch.nn as nn
import torch.nn.functional as F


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
