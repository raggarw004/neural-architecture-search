from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn
from torch.utils.data import DataLoader
from model_builder import Architecture, SearchableCNN


@dataclass
class CandidateResult:
    architecture: Architecture
    validation_accuracy: float
    parameter_count: int
    fitness: float


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            total += labels.numel()
    return correct / max(total, 1)


def train_and_score(
    architecture: Architecture,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
) -> CandidateResult:
    model = SearchableCNN(architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

    accuracy = evaluate(model, validation_loader, device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    # Accuracy is primary; a small complexity penalty favors efficient networks.
    fitness = accuracy - 0.002 * (parameter_count / 1_000_000)
    return CandidateResult(architecture, accuracy, parameter_count, fitness)
