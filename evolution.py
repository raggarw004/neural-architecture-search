from __future__ import annotations
import random
from model_builder import Architecture

CHANNEL_OPTIONS = (16, 24, 32, 48, 64, 96)
KERNEL_OPTIONS = (3, 5)
DEPTH_OPTIONS = (1, 2, 3)
DROPOUT_OPTIONS = (0.0, 0.15, 0.3, 0.45)
HIDDEN_OPTIONS = (64, 128, 256, 384)


def random_architecture(rng: random.Random) -> Architecture:
    depth = rng.choice(DEPTH_OPTIONS)
    channels = []
    current = rng.choice(CHANNEL_OPTIONS[:4])
    for _ in range(depth):
        channels.append(current)
        larger = [value for value in CHANNEL_OPTIONS if value >= current]
        current = rng.choice(larger)

    return Architecture(
        conv_channels=tuple(channels),
        kernel_sizes=tuple(rng.choice(KERNEL_OPTIONS) for _ in range(depth)),
        use_batch_norm=rng.choice((True, False)),
        dropout=rng.choice(DROPOUT_OPTIONS),
        hidden_size=rng.choice(HIDDEN_OPTIONS),
    )


def mutate(parent: Architecture, rng: random.Random) -> Architecture:
    child = parent
    mutation = rng.choice(
        ("depth", "channels", "kernels", "batch_norm", "dropout", "hidden")
    )

    channels = list(child.conv_channels)
    kernels = list(child.kernel_sizes)

    if mutation == "depth":
        if len(channels) < max(DEPTH_OPTIONS) and rng.random() < 0.5:
            channels.append(rng.choice([c for c in CHANNEL_OPTIONS if c >= channels[-1]]))
            kernels.append(rng.choice(KERNEL_OPTIONS))
        elif len(channels) > min(DEPTH_OPTIONS):
            channels.pop()
            kernels.pop()
    elif mutation == "channels":
        index = rng.randrange(len(channels))
        minimum = channels[index - 1] if index > 0 else min(CHANNEL_OPTIONS)
        maximum = channels[index + 1] if index + 1 < len(channels) else max(CHANNEL_OPTIONS)
        choices = [c for c in CHANNEL_OPTIONS if minimum <= c <= maximum]
        channels[index] = rng.choice(choices)
    elif mutation == "kernels":
        index = rng.randrange(len(kernels))
        kernels[index] = rng.choice(KERNEL_OPTIONS)
    elif mutation == "batch_norm":
        child = Architecture(
            child.conv_channels, child.kernel_sizes, not child.use_batch_norm,
            child.dropout, child.hidden_size
        )
    elif mutation == "dropout":
        child = Architecture(
            child.conv_channels, child.kernel_sizes, child.use_batch_norm,
            rng.choice(DROPOUT_OPTIONS), child.hidden_size
        )
    elif mutation == "hidden":
        child = Architecture(
            child.conv_channels, child.kernel_sizes, child.use_batch_norm,
            child.dropout, rng.choice(HIDDEN_OPTIONS)
        )

    if mutation in ("depth", "channels", "kernels"):
        child = Architecture(
            tuple(channels), tuple(kernels), child.use_batch_norm,
            child.dropout, child.hidden_size
        )
    return child


def crossover(a: Architecture, b: Architecture, rng: random.Random) -> Architecture:
    depth = rng.choice((len(a.conv_channels), len(b.conv_channels)))
    source_channels = rng.choice((a, b)).conv_channels
    source_kernels = rng.choice((a, b)).kernel_sizes

    channels = list(source_channels[:depth])
    kernels = list(source_kernels[:depth])

    while len(channels) < depth:
        channels.append(channels[-1] if channels else 32)
    while len(kernels) < depth:
        kernels.append(3)

    channels = channels[:depth]
    kernels = kernels[:depth]

    for index in range(1, len(channels)):
        channels[index] = max(channels[index], channels[index - 1])

    return Architecture(
        conv_channels=tuple(channels),
        kernel_sizes=tuple(kernels),
        use_batch_norm=rng.choice((a.use_batch_norm, b.use_batch_norm)),
        dropout=rng.choice((a.dropout, b.dropout)),
        hidden_size=rng.choice((a.hidden_size, b.hidden_size)),
    )
