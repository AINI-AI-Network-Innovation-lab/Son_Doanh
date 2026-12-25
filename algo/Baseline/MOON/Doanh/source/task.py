"""Task module for MOON + FedDisco."""

import random
from typing import Tuple
from collections import Counter
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from common.partition_methods import PARTITIONERS
from common.transform_methods import TRANSFORM


class Net(nn.Module):
    """CNN with projection head returning ``(logits, z)`` for MOON / FedDisco."""

    def __init__(self, num_classes: int = 10, proj_dim: int = 128):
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


fds = None  # Cache dataset

pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])


def apply_test_transforms(batch: dict) -> dict:
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch


def load_data(
    partition_id: int,
    num_partitions: int,
    batch_size: int,
    data_seed: int,
    enable_random_transform: bool = False,
) -> Tuple[DataLoader, DataLoader, list[int]]:
    """Load partition CIFAR-10 data synchronized by ``data_seed``."""
    global fds
    if fds is None:
        fds = load_dataset("uoft-cs/cifar10", split="train")

    # 1. Chon partitioner chung theo data_seed
    p_rng = random.Random(int(data_seed))
    p_key = p_rng.choice(list(PARTITIONERS.keys()))
    partitioner = PARTITIONERS[p_key]

    partitioner.setup(fds, num_partitions)
    partition = partitioner.load_partition(partition_id, seed=int(data_seed))

    # 2. Tam bo qua boc random transform, mac dinh dung IdentityTransform
    t_seed = int(data_seed) * 100 + int(partition_id)
    if enable_random_transform:
        t_rng = random.Random(t_seed)
        t_key = t_rng.choice(list(TRANSFORM.keys()))
        chosen_transform = TRANSFORM[t_key]
    else:
        chosen_transform = TRANSFORM["identity"]

    t_gen = torch.Generator().manual_seed(t_seed)

    def apply_train_transform(batch: dict) -> dict:
        batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
        return chosen_transform(
            batch,
            generator=t_gen,
            partition_id=partition_id,
            num_partitions=num_partitions,
        )

    if len(partition) >= 5:
        split = partition.train_test_split(test_size=0.2, seed=42)
        tr_raw, te_raw = split["train"], split["test"]
    else:
        tr_raw, te_raw = partition, partition

    train_labels = list(tr_raw["label"])
    train_ds = tr_raw.with_transform(apply_train_transform)
    test_ds = te_raw.with_transform(apply_test_transforms)

    trainloader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return trainloader, testloader, train_labels


def load_centralized_dataset(batch_size: int = 128) -> DataLoader:
    """Load centralized CIFAR-10 test set and return DataLoader."""
    test_dataset = load_dataset("uoft-cs/cifar10", split="test")
    dataset = test_dataset.with_transform(apply_test_transforms)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def compute_discrepancy(labels: list[int], num_classes: int = 10) -> float:
    """Compute L1 discrepancy between local label distribution and uniform global distribution."""
    counts = Counter(labels)
    total = len(labels)
    if total == 0:
        return 0.0
    local_dist = np.array([counts.get(i, 0) / total for i in range(num_classes)], dtype=np.float64)
    global_dist = np.full(num_classes, 1.0 / num_classes, dtype=np.float64)
    return float(np.sum(np.abs(local_dist - global_dist)))


def train(
    net,
    global_net,
    prev_net,
    trainloader,
    epochs,
    lr,
    device,
    moon_mu=1.0,
    temperature=0.5,
):
    """Train local model using MOON (Model-Contrastive Loss)."""
    net.to(device)
    global_net.to(device)
    prev_net.to(device)
    global_net.eval()
    prev_net.eval()
    for p in global_net.parameters():
        p.requires_grad = False
    for p in prev_net.parameters():
        p.requires_grad = False

    criterion = nn.CrossEntropyLoss().to(device)
    cos = nn.CosineSimilarity(dim=-1).to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)

    net.train()
    running_loss, total_steps = 0.0, 0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            logits, z = net(images)
            task_loss = criterion(logits, labels)
            if moon_mu > 0.0:
                with torch.no_grad():
                    _, z_glob = global_net(images)
                    _, z_prev = prev_net(images)
                sim_glob = cos(z, z_glob) / temperature
                sim_prev = cos(z, z_prev) / temperature
                logits_con = torch.cat([sim_glob.unsqueeze(1), sim_prev.unsqueeze(1)], dim=1)
                labels_con = torch.zeros(images.size(0), dtype=torch.long, device=device)
                loss = task_loss + moon_mu * criterion(logits_con, labels_con)
            else:
                loss = task_loss
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            total_steps += 1
    return running_loss / max(1, total_steps)


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss()
    correct, loss, total = 0, 0.0, 0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            logits, _ = net(images)
            loss += float(criterion(logits, labels).item()) * labels.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return (loss / total, correct / total) if total > 0 else (0.0, 0.0)

