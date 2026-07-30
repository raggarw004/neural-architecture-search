from dataclasses import dataclass

@dataclass
class SearchConfig:
    seed: int = 42
    population_size: int = 6
    generations: int = 3
    elite_count: int = 2
    mutation_rate: float = 0.45
    train_samples: int = 6000
    validation_samples: int = 1500
    batch_size: int = 128
    epochs_per_candidate: int = 2
    learning_rate: float = 1e-3
    num_workers: int = 0
