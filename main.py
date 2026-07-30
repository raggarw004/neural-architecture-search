from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import SearchConfig
from evolution import random_architecture, mutate, crossover
from train_candidate import CandidateResult, train_and_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(config: SearchConfig) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    dataset = datasets.FashionMNIST(
        root="data", train=True, download=True, transform=transform
    )

    generator = torch.Generator().manual_seed(config.seed)
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    train_indices = indices[: config.train_samples]
    validation_indices = indices[
        config.train_samples : config.train_samples + config.validation_samples
    ]

    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, validation_loader


def unique_population(population):
    result = []
    seen = set()
    for architecture in population:
        key = json.dumps(architecture.to_dict(), sort_keys=True)
        if key not in seen:
            seen.add(key)
            result.append(architecture)
    return result


def run_search(config: SearchConfig) -> CandidateResult:
    set_seed(config.seed)
    rng = random.Random(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader = make_loaders(config)

    population = unique_population(
        [random_architecture(rng) for _ in range(config.population_size)]
    )
    while len(population) < config.population_size:
        population = unique_population(population + [random_architecture(rng)])

    history = []
    overall_best = None

    for generation in range(1, config.generations + 1):
        print(f"\nGeneration {generation}/{config.generations}")
        results = []
        for index, architecture in enumerate(population, start=1):
            result = train_and_score(
                architecture,
                train_loader,
                validation_loader,
                device,
                config.epochs_per_candidate,
                config.learning_rate,
            )
            results.append(result)
            print(
                f"  Candidate {index}: accuracy={result.validation_accuracy:.3f}, "
                f"parameters={result.parameter_count:,}, "
                f"architecture={architecture.to_dict()}"
            )

        results.sort(key=lambda item: item.fitness, reverse=True)
        best = results[0]
        overall_best = (
            best if overall_best is None or best.fitness > overall_best.fitness
            else overall_best
        )
        history.append({
            "generation": generation,
            "best_accuracy": best.validation_accuracy,
            "best_fitness": best.fitness,
            "best_architecture": best.architecture.to_dict(),
        })

        elites = [result.architecture for result in results[: config.elite_count]]
        next_population = list(elites)

        while len(next_population) < config.population_size:
            if len(elites) >= 2 and rng.random() < 0.5:
                child = crossover(*rng.sample(elites, 2), rng)
            else:
                child = rng.choice(elites)
            if rng.random() < config.mutation_rate:
                child = mutate(child, rng)
            next_population.append(child)

        population = unique_population(next_population)
        while len(population) < config.population_size:
            population = unique_population(population + [random_architecture(rng)])

    output = {
        "configuration": config.__dict__,
        "best_accuracy": overall_best.validation_accuracy,
        "best_fitness": overall_best.fitness,
        "parameter_count": overall_best.parameter_count,
        "best_architecture": overall_best.architecture.to_dict(),
        "history": history,
    }
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/search_results.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    print("\nBest architecture:")
    print(json.dumps(output["best_architecture"], indent=2))
    print(f"Validation accuracy: {output['best_accuracy']:.3f}")
    return overall_best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evolutionary neural architecture search")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    config = SearchConfig(
        generations=args.generations,
        population_size=args.population,
        epochs_per_candidate=args.epochs,
    )
    run_search(config)
