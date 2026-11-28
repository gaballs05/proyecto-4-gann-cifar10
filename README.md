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

### 1.1 Comparación estructural

![Comparación de redes con dos, tres y cuatro bloques](docs/figures/architecture_comparison.svg)

*Figura 1. Tres individuos de la población inicial. Las dimensiones corresponden a la salida del pooling en cada bloque; la última etapa agrupa el promedio global y el clasificador. Los parámetros entrenables se obtuvieron mediante PyTorch.*

### 1.2 Población inicial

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
| [Visualización](src/visualization.py) | Representación de arquitecturas y curvas de fitness |
| [Evidencia estructural](results/architecture_trace.json) | Cromosomas, dimensiones y parámetros |
| [Reproducibilidad](docs/reproducibilidad.md) | Entorno y ejecución de experimentos |

## Referencias

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*. https://arxiv.org/abs/1412.6980
- [PyTorch](https://pytorch.org/), [Torchview](https://github.com/mert-kurttutan/torchview) y [Matplotlib](https://matplotlib.org/).
