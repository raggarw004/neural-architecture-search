# Neural Architecture Search

This project uses an evolutionary algorithm to find CNN architectures for
Fashion MNIST. It trains a group of models on a subset of the dataset, keeps the
best ones, and uses them to create the next generation.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

For a quick run with fewer models and training epochs

```bash
python main.py --generations 2 --population 4 --epochs 1
```

Fashion MNIST downloads automatically on the first run. The best architecture
and the results from each generation are saved to
`outputs/search_results.json`.

## How it works

The search varies the number of convolutional layers, channel counts, kernel
sizes, batch normalization, dropout, and hidden layer size.

Models are ranked by validation accuracy with a small penalty for having more
parameters. The best architectures carry over to the next generation. Crossover
combines settings from two architectures, while mutation changes one setting.

This is a small learning project for exploring how evolutionary search works.
