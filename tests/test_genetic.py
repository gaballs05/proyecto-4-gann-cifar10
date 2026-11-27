import random
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.ga_cifar10 import *
from src.visualization import layer_trace, draw_architecture
import matplotlib.pyplot as plt

def test_architectures():
    for blocks in (2,3,4):
        for kernel in (3,5):
            for pooling in ("max","avg"):
                genes=Chromosome(blocks,(32,64,32,128),kernel,pooling,.25,.001)
                assert DynamicCNN(genes)(torch.zeros(1,3,32,32)).shape == (1,10)
                rows=layer_trace(genes)
                assert len([r for r in rows if r["type"]=="Conv2d"]) == blocks
                assert rows[3*blocks-1]["output"][-2:] == (32//2**blocks,)*2
                assert rows[-1]["output"] == (10,)
                assert sum(r["params"] for r in rows) == sum(p.numel() for p in DynamicCNN(genes).parameters())

def test_genetics():
    rng=random.Random(42)
    population=[random_chromosome(rng) for _ in range(10)]
    scores=list(range(10))
    assert mutate(population[0],rng,0) == population[0]
    for _ in range(20):
        child=mutate(crossover(population[0],population[1],rng),rng,1)
        assert isinstance(child,Chromosome)
    assert next_generation(population,scores,rng,1)[0] == population[-1]
    assert len(next_generation(population,scores,rng,0))==10

def test_training_and_plot_smoke():
    # Datos sintéticos exclusivos de prueba; NO son métricas experimentales.
    g=Chromosome(2,(32,32,32,32),3,"max",.25,.001)
    dataset=TensorDataset(torch.randn(8,3,32,32),torch.arange(8)%10)
    loader=DataLoader(dataset,batch_size=4)
    assert 0 <= evaluate(g,loader,loader,torch.device("cpu"),epochs=1) <= 100
    fig=draw_architecture(g)
    assert len(fig.axes)==1
    plt.close(fig)
