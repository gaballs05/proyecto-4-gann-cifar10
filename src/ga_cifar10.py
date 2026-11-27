"""Búsqueda genética de arquitectura e hiperparámetros en CIFAR-10."""
from dataclasses import dataclass, asdict
import random
import json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

FILTERS = (32, 64, 128)
KERNELS = (3, 5)
POOLS = ("max", "avg")

@dataclass(frozen=True)
class Chromosome:
    blocks: int
    filters: tuple
    kernel: int
    pooling: str
    dropout: float
    learning_rate: float

    def __post_init__(self):
        object.__setattr__(self, "filters", tuple(self.filters))
        if not (self.blocks in (2, 3, 4) and len(self.filters) == 4
                and all(f in FILTERS for f in self.filters)
                and self.kernel in KERNELS and self.pooling in POOLS
                and .1 <= self.dropout <= .5 and 1e-4 <= self.learning_rate <= 1e-2):
            raise ValueError("Cromosoma inválido")

def random_chromosome(rng):
    return Chromosome(rng.choice((2, 3, 4)),
                      tuple(rng.choice(FILTERS) for _ in range(4)),
                      rng.choice(KERNELS), rng.choice(POOLS),
                      rng.uniform(.1, .5), 10 ** rng.uniform(-4, -2))

class DynamicCNN(nn.Module):
    def __init__(self, genes):
        super().__init__()
        self.genes = genes
        layers = []
        channels = 3
        for out in genes.filters[:genes.blocks]:
            layers += [nn.Conv2d(channels, out, genes.kernel, padding=genes.kernel // 2),
                       nn.ReLU(), nn.MaxPool2d(2) if genes.pooling == "max" else nn.AvgPool2d(2)]
            channels = out
        layers.append(nn.AdaptiveAvgPool2d(1))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(genes.dropout), nn.Linear(channels, 10))

    def forward(self, x):
        return self.classifier(self.features(x))

def tournament(population, scores, rng, size=3):
    indices = rng.sample(range(len(population)), min(size, len(population)))
    return population[max(indices, key=lambda i: scores[i])]

def crossover(a, b, rng):
    return Chromosome(rng.choice((a.blocks, b.blocks)),
                      tuple(rng.choice((x, y)) for x, y in zip(a.filters, b.filters)),
                      rng.choice((a.kernel, b.kernel)), rng.choice((a.pooling, b.pooling)),
                      rng.choice((a.dropout, b.dropout)), rng.choice((a.learning_rate, b.learning_rate)))

def mutate(g, rng, probability=.15):
    if not 0 <= probability <= 1:
        raise ValueError("Probabilidad inválida")
    def categorical(value, choices):
        return rng.choice([x for x in choices if x != value]) if rng.random() < probability else value
    return Chromosome(
        categorical(g.blocks, (2, 3, 4)),
        tuple(categorical(x, FILTERS) for x in g.filters),
        categorical(g.kernel, KERNELS), categorical(g.pooling, POOLS),
        min(.5, max(.1, g.dropout + rng.uniform(-.1, .1))) if rng.random() < probability else g.dropout,
        min(1e-2, max(1e-4, g.learning_rate * 10 ** rng.uniform(-.4, .4))) if rng.random() < probability else g.learning_rate)

def next_generation(population, scores, rng, elite_count=1, mutation_rate=.15):
    if not 0 <= elite_count < len(population):
        raise ValueError("Número de élites inválido")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    children = [population[i] for i in order[:elite_count]]
    while len(children) < len(population):
        a, b = (tournament(population, scores, rng) for _ in range(2))
        children.append(mutate(crossover(a, b, rng), rng, mutation_rate))
    return children

def load_cifar10(data_dir="data", train_size=10000, val_size=2000, batch_size=128, seed=42):
    from torchvision import datasets, transforms
    transform = transforms.Compose([transforms.ToTensor(),
        transforms.Normalize((.4914,.4822,.4465), (.247,.243,.261))])
    dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform)
    if train_size < 1 or val_size < 1 or train_size + val_size > len(dataset):
        raise ValueError("Partición inválida")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed)).tolist()
    return (DataLoader(Subset(dataset, indices[:train_size]), batch_size=batch_size, shuffle=True,
                       generator=torch.Generator().manual_seed(seed)),
            DataLoader(Subset(dataset, indices[train_size:train_size+val_size]), batch_size=batch_size))

def evaluate(genes, train, val, device, epochs=5, seed=42):
    # Mismo estado inicial aleatorio y orden de minibatches para todas las evaluaciones.
    torch.manual_seed(seed)
    if train.generator is not None:
        train.generator.manual_seed(seed)
    model = DynamicCNN(genes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=genes.learning_rate)
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val:
            prediction = model(x.to(device)).argmax(1).cpu()
            correct += int((prediction == y).sum())
            total += len(y)
    return 100 * correct / total

def run_experiment(train, val, device, population_size=10, generations=5, epochs=5,
                   elite_count=1, mutation_rate=.15, seed=42):
    if population_size < 3 or generations < 1 or epochs < 1:
        raise ValueError("Configuración experimental inválida")
    rng = random.Random(seed)
    population = [random_chromosome(rng) for _ in range(population_size)]
    history, individuals = [], []
    # Se evalúan todos los individuos, incluso élites, con idéntico protocolo.
    for generation in range(1, generations + 1):
        scores = []
        for index, genes in enumerate(population):
            accuracy = evaluate(genes, train, val, device, epochs, seed)
            scores.append(accuracy)
            individuals.append(dict(generation=generation, individual=index+1,
                                    accuracy=accuracy, chromosome=asdict(genes)))
            print(f"Gen {generation}/{generations} | CNN {index+1}/{population_size} | {accuracy:.2f}%", flush=True)
        best = max(range(len(scores)), key=lambda i: scores[i])
        history.append(dict(generation=generation, best_accuracy=scores[best],
                            average_accuracy=sum(scores)/len(scores), best_chromosome=asdict(population[best])))
        if generation < generations:
            population = next_generation(population, scores, rng, elite_count, mutation_rate)
    return dict(history=history, individuals=individuals)

BASELINE = Chromosome(3, (32,64,128,128), 3, "max", .25, .001)

def run_all(out_dir="results", data_dir="data", seed=42):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    train, val = load_cifar10(data_dir, seed=seed)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, elite_count in (("elitism", 1), ("no_elitism", 0)):
        results[name] = run_experiment(train, val, device, elite_count=elite_count, seed=seed)
        (out / f"{name}.json").write_text(json.dumps(results[name], indent=2))
    results["baseline"] = dict(accuracy=evaluate(BASELINE, train, val, device, seed=seed), chromosome=asdict(BASELINE))
    (out / "baseline.json").write_text(json.dumps(results["baseline"], indent=2))
    return results

if __name__ == "__main__":
    run_all()
