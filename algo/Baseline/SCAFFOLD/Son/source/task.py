"""Task module for FedNova + SCAFFOLD (Son)."""

import random
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor

from common.partition_methods import PARTITIONERS
from common.transform_methods import TRANSFORM


class Net(nn.Module):
    """Simple CNN for 32x32 RGB image classification (CIFAR-10)."""

    def __init__(self, num_classes: int = 10):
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


def train(net, trainloader, max_steps, lr, device, c_k, c_global):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    net.train()
    total_loss, total_steps = 0.0, 0
    while total_steps < max_steps:
        for batch in trainloader:
            if total_steps >= max_steps:
                break
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            with torch.no_grad():
                for name, param in net.named_parameters():
                    if param.grad is not None and name in c_global and name in c_k:
                        param.grad.data.add_(c_global[name].to(device) - c_k[name].to(device))
            optimizer.step()
            total_loss += float(loss.item())
            total_steps += 1
    return total_loss / max(1, total_steps)


def test(net, testloader, device):
    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss()
    correct, loss, total = 0, 0.0, 0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += float(criterion(outputs, labels).item()) * labels.size(0)
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    return (loss / total, correct / total) if total > 0 else (0.0, 0.0)

