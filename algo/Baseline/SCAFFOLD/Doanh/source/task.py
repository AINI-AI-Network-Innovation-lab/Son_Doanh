"""Task module for SCAFFOLD + FedEntropy (Doanh)."""

import random
from typing import Tuple
import math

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


def get_zero_control_variate(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: torch.zeros_like(param.data, device="cpu") for name, param in model.named_parameters()}


def compute_shannon_entropy(probs: list[float], eps: float = 1e-12) -> float:
    return -sum(p * math.log(max(p, eps)) for p in probs)


def train(net, trainloader, epochs, lr, device, server_c, client_c, num_classes=10):
    net.to(device)
    c_diff = {name: (server_c[name] - client_c[name]).to(device) for name, _ in net.named_parameters()}
    grad_accum = {name: torch.zeros_like(param.data, device=device) for name, param in net.named_parameters()}
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.0)

    net.train()
    running_loss, num_steps = 0.0, 0
    soft_label_sum = torch.zeros(num_classes, device=device)
    total_samples = 0

    for epoch in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = criterion(outputs, labels)
            loss.backward()
            with torch.no_grad():
                for name, param in net.named_parameters():
                    if param.grad is not None:
                        grad_accum[name].add_(param.grad)
                        param.grad.add_(c_diff[name])
                if epoch == epochs - 1:
                    probs = F.softmax(outputs.detach(), dim=-1)
                    soft_label_sum += probs.sum(dim=0)
                    total_samples += labels.size(0)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=10.0)
            optimizer.step()
            running_loss += float(loss.item())
            num_steps += 1

    new_client_c, delta_c = {}, {}
    with torch.no_grad():
        for name, _ in net.named_parameters():
            c_plus = (grad_accum[name] / max(num_steps, 1)).cpu()
            new_client_c[name] = c_plus
            delta_c[name] = c_plus - client_c[name]

    avg_soft_labels = (soft_label_sum / max(total_samples, 1)).cpu().tolist()
    return running_loss / max(num_steps, 1), new_client_c, delta_c, avg_soft_labels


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

