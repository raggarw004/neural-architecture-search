# Neural Architecture Search

A runnable evolutionary Neural Architecture Search project. It creates CNN
architectures, trains each candidate on a Fashion-MNIST subset, ranks candidates,
keeps the strongest architectures, and produces new candidates using mutation
and crossover.

## Run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Faster demo:

```bash
python main.py --generations 2 --population 4 --epochs 1
```

The best architecture and generation history are written to
`outputs/search_results.json`.

## Main ideas

- **Genome:** convolution channels, kernel sizes, batch normalization, dropout,
  and hidden-layer size.
- **Fitness:** validation accuracy with a small parameter-count penalty.
- **Selection:** retain the strongest candidates.
- **Evolution:** crossover and mutation create the next generation.

This is a portfolio-scale educational implementation, not a distributed
production NAS system.
