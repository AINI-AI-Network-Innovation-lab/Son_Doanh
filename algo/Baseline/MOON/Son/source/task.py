"""Task module for FedNova + MOON (Son)."""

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


def model_contrastive_loss(z, z_glob, z_prev, temperature=0.5):
    cos_sim = nn.CosineSimilarity(dim=-1)
    sim_pos = cos_sim(z, z_glob).reshape(-1, 1) / temperature
    if z_prev is None:
        return torch.tensor(0.0, device=z.device)
    sim_neg = cos_sim(z, z_prev).reshape(-1, 1) / temperature
    logits = torch.cat([sim_pos, sim_neg], dim=1)
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=z.device)
    return nn.CrossEntropyLoss()(logits, labels)


def train(model, trainloader, global_model, prev_model, s_k, lr, device, mu=1.0, temperature=0.5, epochs=1):
    del epochs
    model.train()
    global_model.eval()
    if prev_model is not None:
        prev_model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss()
    running_loss, total_steps = 0.0, 0
    while total_steps < s_k:
        for batch in trainloader:
            if total_steps >= s_k:
                break
            images = batch["img"].to(device)
            labels = batch["label"].to(device)
            logits, z = model(images)
            with torch.no_grad():
                _, z_glob = global_model(images)
                z_prev = prev_model(images)[1] if prev_model is not None else None
            loss = criterion(logits, labels) + mu * model_contrastive_loss(z, z_glob, z_prev, temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            total_steps += 1
    return running_loss / max(1, total_steps)


def test(net, testloader, device):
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

