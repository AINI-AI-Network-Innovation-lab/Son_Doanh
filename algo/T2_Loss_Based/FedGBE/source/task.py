"""Task module for FedGBE (Hellinger generalization bound disagreement)."""

import random
from typing import Tuple
import math
from typing import Iterable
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


def train(net, trainloader, epochs, lr, device):
    """Train the model on the local training set."""
    net.to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    total_steps = 0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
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
    correct, loss = 0, 0.0
    total = 0
    with torch.no_grad():
        for batch in testloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            loss += float(criterion(outputs, labels).item()) * labels.size(0)
            correct += int((outputs.argmax(dim=1) == labels).sum().item())
            total += int(labels.size(0))
    if total == 0:
        return 0.0, 0.0
    return loss / total, correct / total


def evaluate_per_sample_jsd_losses(
    model: nn.Module, dataloader: DataLoader, device: torch.device
) -> np.ndarray:
    model.to(device)
    was_training = model.training
    model.eval()
    losses: list[np.ndarray] = []
    log2 = math.log(2.0)

    with torch.no_grad():
        for batch in dataloader:
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            outputs = model(images)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            probs = F.softmax(outputs, dim=-1).clamp(min=1e-12, max=1.0)
            one_hot = F.one_hot(labels, num_classes=probs.size(-1)).float()
            mix = (0.5 * (probs + one_hot)).clamp(min=1e-12)
            kl_p_m = torch.sum(probs * (torch.log(probs) - torch.log(mix)), dim=-1)
            true_mix = mix.gather(dim=1, index=labels.unsqueeze(1)).squeeze(1)
            kl_y_m = -torch.log(true_mix)
            jsd = torch.clamp(0.5 * (kl_p_m + kl_y_m) / log2, min=0.0, max=1.0)
            losses.append(jsd.cpu().numpy())

    if was_training:
        model.train()
    return np.concatenate(losses).astype(np.float64) if losses else np.empty(0, dtype=np.float64)


def compute_bound_disagreement(
    per_sample_losses: Iterable[float],
    hellinger_eps: float = 0.2,
    num_delta_points: int = 10,
    bound_m: float = 1.0,
) -> tuple[float, float]:
    arr = np.asarray(list(per_sample_losses), dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    l2 = np.clip(arr * arr, 0.0, bound_m * bound_m)
    mu2 = float(np.mean(l2))
    var2 = float(np.var(l2, ddof=1)) if arr.size > 1 else 0.0
    if var2 <= 1e-12:
        return 0.0, 0.0

    m2 = float(bound_m) ** 2
    std2 = math.sqrt(var2)
    deltas = np.linspace(0.0, float(hellinger_eps), max(1, int(num_delta_points)) + 1)[1:]
    rho2_u_max = 1.0 - (1.0 + ((m2 - mu2) / std2) ** 2) ** -0.5 if (m2 - mu2) > 1e-12 else 0.0
    rho2_l_max = 1.0 - (1.0 + (mu2 / std2) ** 2) ** -0.5 if mu2 > 1e-12 else 0.0

    eta = 0.0
    for delta in deltas:
        d2 = float(delta) ** 2
        if (m2 - mu2) > 1e-12 and rho2_u_max > 0.0:
            rho2_u = min(d2, rho2_u_max)
            lam_u = math.sqrt(max(0.0, rho2_u * (2.0 - rho2_u) * (1.0 - rho2_u) ** 2))
            delta_u = rho2_u * (2.0 - rho2_u) * ((m2 - mu2) - var2 / (m2 - mu2))
            upper = mu2 + 2.0 * lam_u * std2 + delta_u
        else:
            upper = mu2
        if mu2 > 1e-12 and rho2_l_max > 0.0:
            rho2_l = min(d2, rho2_l_max)
            lam_l = math.sqrt(max(0.0, rho2_l * (2.0 - rho2_l) * (1.0 - rho2_l) ** 2))
            delta_l = rho2_l * (2.0 - rho2_l) * (mu2 - var2 / mu2)
            lower = mu2 - 2.0 * lam_l * std2 - delta_l
        else:
            lower = mu2
        eta += abs(upper - lower)
    return float(eta), float(var2)
