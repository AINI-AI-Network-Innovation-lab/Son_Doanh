"""pytorchexample: A Flower / PyTorch app with MOON & FedDisco."""

from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.data import (
    load_cifar10_centralized,
    load_data as _common_load_data,
)


class Net(nn.Module):
    def __init__(self, num_classes: int = 10, proj_dim: int = 128):
        super(Net, self).__init__()
        # Backbone dựa trên thiết kế CNN ban đầu
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 256)

        # Projection head cho MOON
        self.proj_head = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim),
        )
        # Tầng phân loại cuối (Classifier)
        self.fc2 = nn.Linear(proj_dim, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 32x32 -> 16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 16x16 -> 8x8
        x = x.view(-1, 64 * 8 * 8)
        h = F.relu(self.fc1(x))

        z = self.proj_head(h)
        logits = self.fc2(z)
        return logits, z


def compute_discrepancy(labels_or_dataset, num_classes: int = 10) -> float:
    """Tính độ lệch phân phối L1 (d_k) giữa Client và phân phối đều toàn cục."""
    labels = (
        labels_or_dataset["label"]
        if isinstance(labels_or_dataset, dict) or hasattr(labels_or_dataset, "column_names")
        else labels_or_dataset
    )
    counts = Counter(labels)
    total = len(labels)
    if total == 0:
        return 0.0
    local_dist = np.array([counts.get(i, 0) / total for i in range(num_classes)])
    global_dist = np.full(num_classes, 1.0 / num_classes)
    return float(np.sum(np.abs(local_dist - global_dist)))


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    alpha: float = 0.5,
    seed: int = 42,
    augment: bool = False,
    cifar_stats: bool = False,
    dynamic_partition: bool = False,
    server_round: int = 1,
    schedule_mode: str = "random",
):
    """Load CIFAR-10 partition (static or per-round dynamic) và tính discrepancy cho FedDisco."""
    trainloader, testloader, train_labels = _common_load_data(
        partition_id=partition_id,
        num_partitions=num_partitions,
        batch_size=batch_size,
        alpha=alpha,
        seed=seed,
        augment=augment,
        cifar_stats=cifar_stats,
        dynamic_partition=dynamic_partition,
        server_round=server_round,
        schedule_mode=schedule_mode,
    )
    discrepancy = compute_discrepancy(train_labels, num_classes=10)
    return trainloader, testloader, discrepancy


def load_centralized_dataset(batch_size: int = 128, cifar_stats: bool = False):
    """Load test set and return dataloader."""
    return load_cifar10_centralized(batch_size=batch_size, cifar_stats=cifar_stats)


def train(
    net: nn.Module,
    global_net: nn.Module,
    prev_net: nn.Module,
    trainloader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    moon_mu: float = 1.0,
    temperature: float = 0.5,
):
    """Huấn luyện mô hình cục bộ sử dụng MOON (Model-Contrastive Loss)."""
    net.to(device)
    global_net.to(device)
    prev_net.to(device)

    global_net.eval()
    prev_net.eval()
    for param in global_net.parameters():
        param.requires_grad = False
    for param in prev_net.parameters():
        param.requires_grad = False

    criterion = nn.CrossEntropyLoss().to(device)
    cos = nn.CosineSimilarity(dim=-1).to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)

    net.train()
    running_loss = 0.0

    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()

            logits, z = net(images)
            task_loss = criterion(logits, labels)

            # Tính Contrastive Loss của MOON
            if moon_mu > 0:
                with torch.no_grad():
                    _, z_glob = global_net(images)
                    _, z_prev = prev_net(images)

                sim_glob = cos(z, z_glob) / temperature
                sim_prev = cos(z, z_prev) / temperature

                logits_con = torch.cat(
                    [sim_glob.unsqueeze(1), sim_prev.unsqueeze(1)], dim=1
                )
                labels_con = torch.zeros(
                    images.size(0), dtype=torch.long, device=device
                )
                loss_con = criterion(logits_con, labels_con)
                loss = task_loss + moon_mu * loss_con
            else:
                loss = task_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            logits, _ = net(images)
            loss += criterion(logits, labels).item()
            correct += (torch.max(logits.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy