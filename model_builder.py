from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
import torch
from torch import nn


@dataclass(frozen=True)
class Architecture:
    conv_channels: tuple[int, ...]
    kernel_sizes: tuple[int, ...]
    use_batch_norm: bool
    dropout: float
    hidden_size: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["conv_channels"] = list(self.conv_channels)
        data["kernel_sizes"] = list(self.kernel_sizes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Architecture":
        return cls(
            conv_channels=tuple(data["conv_channels"]),
            kernel_sizes=tuple(data["kernel_sizes"]),
            use_batch_norm=bool(data["use_batch_norm"]),
            dropout=float(data["dropout"]),
            hidden_size=int(data["hidden_size"]),
        )


class SearchableCNN(nn.Module):
    def __init__(self, architecture: Architecture, num_classes: int = 10):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1

        for out_channels, kernel_size in zip(
            architecture.conv_channels, architecture.kernel_sizes
        ):
            padding = kernel_size // 2
            layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
            )
            if architecture.use_batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(2))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            flattened_size = self.features(dummy).flatten(1).shape[1]

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, architecture.hidden_size),
            nn.ReLU(),
            nn.Dropout(architecture.dropout),
            nn.Linear(architecture.hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
