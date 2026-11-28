# Búsqueda genética de arquitecturas neuronales sobre CIFAR-10

**Proyecto 4 · Aprendizaje Máquina · Otoño 2026**

**Integrantes:** Javier Uceix y Gabriel Vallejo Castro

## Introducción

A diferencia de los proyectos anteriores, en los cuales entrenábamos redes neuronales con arquitecturas previamente definidas, en este proyecto desarrollamos un algoritmo genético capaz de explorar, construir y evaluar distintas arquitecturas de redes neuronales convolucionales (CNN), con el objetivo de identificar la configuración que presente el mejor desempeño en la clasificación de imágenes.

La búsqueda abarca dos niveles de optimización: Adam ajusta los pesos de cada red, mientras que el algoritmo genético explora el espacio de arquitecturas e hiperparámetros. El desempeño de una arquitectura se determina mediante su precisión de validación después de cinco épocas.

## Objetivos

- Construir CNN dinámicas a partir de una representación cromosómica.
- Implementar selección por torneo, cruce uniforme, mutación y elitismo desde cero.
- Analizar el efecto del elitismo sobre la evolución del fitness.
- Comparar las arquitecturas evolucionadas con una CNN de referencia bajo condiciones equivalentes.

## 1. Representación de la arquitectura

| Gen | Dominio |
|---|---|
| Bloques convolucionales | 2, 3 o 4 |
| Filtros por bloque | 32, 64 o 128 |
| Kernel | 3 × 3 o 5 × 5 |
| Pooling | Máximo o promedio |
| Dropout | 0.1–0.5 |
| Learning rate | 10⁻⁴–10⁻² |

Cada bloque aplica convolución, ReLU y pooling. La clasificación final utiliza promedio global, dropout y una capa lineal de diez salidas.

### Implementación del cromosoma y la CNN dinámica

El código siguiente se extrae de [`src/ga_cifar10.py`](src/ga_cifar10.py). Los fragmentos reproducen la implementación del proyecto; las importaciones y funciones auxiliares se conservan en sus módulos originales.

**Codificación de los genes.** La clase valida los límites de cada hiperparámetro y mantiene cuatro posiciones de filtros para permitir el cruce entre arquitecturas de diferente profundidad.

```python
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
```



**Construcción de la red.** El cromosoma determina la cantidad de bloques, sus canales, el kernel, el pooling y el dropout. La última capa devuelve diez logits, uno por clase de CIFAR-10.

```python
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
```


### 1.1 Comparación estructural

![Comparación de redes con dos, tres y cuatro bloques](docs/figures/architecture_comparison.svg)

*Figura 1. Tres individuos de la población inicial. Las dimensiones corresponden a la salida del pooling en cada bloque; la última etapa agrupa el promedio global y el clasificador. Los parámetros entrenables se obtuvieron mediante PyTorch.*

### 1.2 Población inicial

La función `random_chromosome` genera las configuraciones iniciales dentro de los dominios definidos. La tasa de aprendizaje se muestrea en escala logarítmica.

```python
def random_chromosome(rng):
    return Chromosome(rng.choice((2, 3, 4)),
                      tuple(rng.choice(FILTERS) for _ in range(4)),
                      rng.choice(KERNELS), rng.choice(POOLS),
                      rng.uniform(.1, .5), 10 ** rng.uniform(-4, -2))
```


![Diez arquitecturas de la población inicial](docs/figures/initial_population.svg)

*Figura 2. Población inicial generada con semilla 42. Se verificó la propagación de cada red hasta una salida de diez logits. La profundidad, los canales y el kernel determinan el número de parámetros del modelo.*

## 2. Metodología experimental

| Condición | Configuración |
|---|---|
| Conjunto de datos | CIFAR-10 |
| Entrenamiento / validación | 10 000 / 2 000 imágenes |
| Población y generaciones | 10 individuos × 5 generaciones |
| Épocas por evaluación | 5 |
| Optimizador / pérdida | Adam / entropía cruzada |
| Fitness | Accuracy de validación en la quinta época |
| Selección | Torneo de tres individuos |
| Cruce | Uniforme |
| Mutación | Probabilidad de 0.15 por gen |
| Experimentos | Con una élite, sin elitismo y CNN manual |

Las dos variantes parten de la misma población inicial. Se conservan la partición de datos y el presupuesto de entrenamiento; cada candidato se entrena desde cero.

### 2.1 Carga y partición de CIFAR-10

La normalización se aplica antes de formar los lotes. La permutación reproducible con semilla 42 crea dos subconjuntos disjuntos; las 10 000 imágenes de prueba oficiales no intervienen en esta evaluación.

```python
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
```



### 2.2 Operadores del algoritmo genético

**Selección por torneo.** Se muestrean tres candidatos y se elige el de mayor precisión de validación.

```python
def tournament(population, scores, rng, size=3):
    indices = rng.sample(range(len(population)), min(size, len(population)))
    return population[max(indices, key=lambda i: scores[i])]
```


**Cruce uniforme.** Cada componente del cromosoma se hereda de uno de los dos padres.

```python
def crossover(a, b, rng):
    return Chromosome(rng.choice((a.blocks, b.blocks)),
                      tuple(rng.choice((x, y)) for x, y in zip(a.filters, b.filters)),
                      rng.choice((a.kernel, b.kernel)), rng.choice((a.pooling, b.pooling)),
                      rng.choice((a.dropout, b.dropout)), rng.choice((a.learning_rate, b.learning_rate)))
```


**Mutación.** Se introducen cambios con probabilidad de 0.15 por gen, manteniendo los hiperparámetros en sus dominios válidos.

```python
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
```


**Elitismo y renovación.** Se preserva una arquitectura si `elite_count=1`; con `elite_count=0` toda la población se genera mediante selección, cruce y mutación. El entrenamiento posterior vuelve a evaluar cada individuo desde cero.

```python
def next_generation(population, scores, rng, elite_count=1, mutation_rate=.15):
    if not 0 <= elite_count < len(population):
        raise ValueError("Número de élites inválido")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    children = [population[i] for i in order[:elite_count]]
    while len(children) < len(population):
        a, b = (tournament(population, scores, rng) for _ in range(2))
        children.append(mutate(crossover(a, b, rng), rng, mutation_rate))
    return children
```



### 2.3 Entrenamiento y cálculo del fitness

El experimento publicado utilizó [`src/distributed_experiment.py`](src/distributed_experiment.py). La función siguiente realiza el entrenamiento efectivo de cada candidato durante cinco épocas y registra pérdida, aciertos, precisión de validación, tiempo y configuración. El fitness se calcula con las 2 000 imágenes reservadas para validación.

```python
def train_candidate(genes):
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    train,val=load_cifar10("data",seed=SEED)
    train,val=cached_loader(train,True),cached_loader(val,False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model=DynamicCNN(genes).to(device=device,memory_format=torch.channels_last)
    opt=torch.optim.Adam(model.parameters(),lr=genes.learning_rate)
    criterion=nn.CrossEntropyLoss()
    losses=[]
    t0=time.monotonic()
    for epoch in range(5):
        model.train(); loss_sum=0.; total=0
        for x,y in train:
            x=x.to(device=device,memory_format=torch.channels_last); y=y.to(device)
            opt.zero_grad(set_to_none=True)
            loss=criterion(model(x),y); loss.backward(); opt.step()
            loss_sum+=loss.item()*len(y); total+=len(y)
        losses.append(loss_sum/total)
        print(f"Epoch {epoch+1}/5 | loss {losses[-1]:.5f}",flush=True)
    model.eval(); correct=total=0
    with torch.no_grad():
        for x,y in val:
            logits=model(x.to(device=device,memory_format=torch.channels_last)).cpu()
            correct+=int((logits.argmax(1)==y).sum()); total+=len(y)
    assert total==2000
    return model,{"accuracy":100*correct/total,"correct":correct,"validation_count":total,
        "train_loss":losses,"elapsed_seconds":round(time.monotonic()-t0,2),
        "torch_version":torch.__version__,"device":str(device),"seed":SEED,"chromosome":asdict(genes)}
```



### 2.4 Ejecución de las dos variantes

Se inicializan ambas poblaciones con los mismos cromosomas y estado aleatorio. Cada trabajador independiente recibe un individuo, entrena la CNN y guarda su registro y sus pesos.

```python
def initialize():
    rng=random.Random(SEED)
    pop=[asdict(random_chromosome(rng)) for _ in range(10)]
    write("state/state.json",{v:{"population":pop,"rng":rng.getstate(),"history":[],"individuals":[]} for v in VARIANTS})
```



```python
def worker(variant,generation,individual):
    if variant=="baseline":
        genes=BASELINE
    else:
        genes=Chromosome(**read("state/state.json")[variant]["population"][individual-1])
    model,record=train_candidate(genes)
    record.update(variant=variant,generation=generation,individual=individual)
    print(json.dumps(record),flush=True)
    write("worker/record.json",record)
    torch.save({"chromosome":asdict(genes),"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}},
               "worker/model.pt")
```


La consolidación por generación reúne los diez registros de cada variante, calcula máximo y promedio de fitness y selecciona la mejor arquitectura. En la quinta generación guarda los pesos del ganador; en las anteriores crea la siguiente población. El siguiente fragmento pertenece al interior de `aggregate` (se ajustó únicamente la indentación para facilitar la lectura).

```python
scores=[r["accuracy"] for r in records]
best=max(range(10),key=lambda i:scores[i])
s["history"].append({"generation":generation,"best_accuracy":scores[best],
    "average_accuracy":sum(scores)/10,"best_chromosome":s["population"][best]})
s["individuals"].extend(records)
if generation==5:
    import shutil
    Path("final_models").mkdir(exist_ok=True)
    shutil.copy2(paths[best+1],f"final_models/{v}.pt")
else:
    rng=random.Random(); rng.setstate(tuples(s["rng"]))
    s["population"]=[asdict(g) for g in next_generation(
        [Chromosome(**g) for g in s["population"]],scores,rng,1 if v=="elitism" else 0)]
    s["rng"]=rng.getstate()
```


La [CNN convencional](results/baseline_architecture.png) utiliza una configuración fija definida en el mismo módulo genético.

```python
BASELINE = Chromosome(3, (32,64,128,128), 3, "max", .25, .001)
```


El [workflow distribuido](.github/workflows/distributed.yml) coordina los trabajadores y la consolidación; las gráficas y los archivos de resultados se generan posteriormente a partir de sus registros.
## 3. Evidencia de construcción

La ejecución estructural en PyTorch 2.10.0 (CPU) verificó diez individuos de la población inicial y doce combinaciones adicionales de profundidad, kernel y pooling. Todas las redes produjeron diez logits.

| Individuo | Bloques | Filtros activos | Kernel | Parámetros entrenables |
|---|---:|---|---|---:|
| 04 | 2 | 32, 128 | 5 × 5 | 106 250 |
| 08 | 3 | 32, 64, 64 | 5 × 5 | 156 810 |
| 01 | 4 | 32, 32, 128, 64 | 3 × 3 | 121 578 |

Estos valores corresponden a la estructura de las redes; las métricas experimentales obtenidas mediante entrenamiento se presentan a continuación.

## 4. Resultados experimentales

Se completaron las 101 evaluaciones (50 con elitismo, 50 sin elitismo y una CNN de referencia), con cinco épocas por evaluación. La [ejecución distribuida](https://github.com/gaballs05/proyecto-4-gann-cifar10/actions/runs/46052329977) finalizó correctamente, incluidos los trabajos de consolidación y publicación.

| Modelo | Accuracy de validación | Diferencia frente a la referencia |
|---|---:|---:|
| Búsqueda con elitismo | 53.90 % | +11.35 puntos porcentuales |
| Búsqueda sin elitismo | 53.25 % | +10.70 puntos porcentuales |
| CNN de referencia | 42.55 % | — |

![Comparación experimental](results/comparison.png)

*Figura 3. Precisión de validación de los modelos seleccionados y de la CNN de referencia.*

### 4.1 Evolución del fitness

| Generación | Máximo con elitismo | Promedio con elitismo | Máximo sin elitismo | Promedio sin elitismo |
|---:|---:|---:|---:|---:|
| 1 | 45.35 % | 40.83 % | 45.25 % | 40.40 % |
| 2 | 51.50 % | 42.04 % | 42.85 % | 38.98 % |
| 3 | 52.40 % | 45.13 % | 51.95 % | 43.70 % |
| 4 | 52.40 % | 45.28 % | 51.95 % | 41.86 % |
| 5 | 53.90 % | 47.84 % | 53.25 % | 40.82 % |

![Evolución del fitness máximo y promedio](results/fitness.png)

*Figura 4. Evolución observada durante las cinco generaciones de cada variante.*

### 4.2 Arquitectura ganadora

La configuración con mayor precisión de validación corresponde a cuatro bloques convolucionales, con 64, 64, 32 y 128 filtros respectivamente, kernels de 5 × 5, max pooling, dropout de 0.33094 y una tasa de aprendizaje de 0.0025653.

![Arquitecturas de la quinta generación con elitismo](results/elitism_generation_5.png)

*Figura 5. Arquitecturas de la quinta generación con elitismo.*

Las figuras de todas las generaciones se encuentran en [results](results/). Los pesos finales de los tres modelos están disponibles en [results/models](results/models/).

## 5. Discusión y conclusiones

En esta ejecución, ambas estrategias de búsqueda superaron la CNN manual. La variante con elitismo obtuvo una precisión máxima 0.65 puntos porcentuales superior a la variante sin elitismo y un promedio final 7.02 puntos superior. En la variante sin elitismo, el máximo descendió en la segunda generación antes de recuperarse; el promedio también fluctuó. Estos resultados ilustran el efecto de preservar candidatos competitivos, sin demostrar una superioridad universal del elitismo.

La búsqueda permitió descubrir arquitecturas e hiperparámetros sin fijarlos manualmente de antemano. Los resultados corresponden a la partición de validación de 2 000 imágenes, no al conjunto de prueba independiente. Una sola ejecución por estrategia, cinco épocas por modelo y el subconjunto de entrenamiento limitan la generalización estadística de las conclusiones. Las métricas deben interpretarse dentro de ese presupuesto experimental.

Los registros completos permiten reproducir el análisis: [comparación](results/comparison.csv), [individuos con elitismo](results/elitism_individuals.csv), [individuos sin elitismo](results/no_elitism_individuals.csv), [generaciones con elitismo](results/elitism_generations.csv) y [generaciones sin elitismo](results/no_elitism_generations.csv).

## 6. Desarrollo del proyecto

El [Jupyter Notebook](notebooks/Proyecto_4_GANN_CIFAR10.ipynb) integra el fundamento teórico, la implementación, el análisis de arquitecturas y el protocolo experimental.

| Recurso | Contenido |
|---|---|
| [Notebook principal](notebooks/Proyecto_4_GANN_CIFAR10.ipynb) | Desarrollo académico y presentación |
| [Código de búsqueda](src/ga_cifar10.py) | CNN, operadores evolutivos y fitness |
| [Entrenamiento distribuido](src/distributed_experiment.py) | Entrenamiento efectivo, registros y consolidación |
| [Visualización](src/visualization.py) | Representación de arquitecturas y curvas de fitness |
| [Evidencia estructural](results/architecture_trace.json) | Cromosomas, dimensiones y parámetros |
| [Reproducibilidad](docs/reproducibilidad.md) | Entorno y ejecución de experimentos |

## Referencias

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. https://arxiv.org/abs/1412.6980
- [PyTorch](https://pytorch.org/), [Torchview](https://github.com/mert-kurttutan/torchview) y [Matplotlib](https://matplotlib.org/).
