# Proyecto 4 — Genetic Neural Architecture & Hyperparameter Search on CIFAR-10

**Aprendizaje Máquina | Otoño 2026**  
**Integrantes:** pendientes de confirmar (equipo de dos personas).

## Planteamiento

A diferencia de los proyectos anteriores, en los cuales entrenábamos redes neuronales con arquitecturas previamente definidas, en este proyecto desarrollamos un algoritmo genético capaz de explorar, construir y evaluar distintas arquitecturas de redes neuronales convolucionales, con el objetivo de identificar la configuración que presente el mejor desempeño en la clasificación de imágenes.

El algoritmo genético explora arquitecturas e hiperparámetros; Adam ajusta los pesos de cada CNN. Ambos procesos tienen objetivos distintos.

## Requisitos experimentales

| Parámetro | Configuración |
|---|---|
| Dataset | CIFAR-10, 10 clases |
| Partición | 10 000 entrenamiento, 2 000 validación, disjuntas |
| Población | 10 individuos |
| Generaciones | 5 por variante |
| Épocas | 5 por evaluación |
| Optimización | Adam, CrossEntropyLoss |
| Fitness | Accuracy de validación al terminar la quinta época |
| Selección | Torneo de 3 |
| Cruce | Uniforme |
| Mutación | 15% por gen (decisión experimental) |
| Elitismo | Comparación entre 1 y 0 élites |
| Baseline | CNN manual, mismas condiciones |

## Visualización de arquitecturas

La sección 3 del [Notebook](notebooks/Proyecto_4_GANN_CIFAR10.ipynb) contiene un laboratorio interactivo para modificar los seis grupos de genes: bloques, filtros independientes por bloque, kernel, pooling, dropout y learning rate.

- **Matplotlib:** dibuja una representación didáctica usando las formas y parámetros obtenidos de una pasada real de PyTorch mediante forward hooks.
- **Torchview:** grafo técnico opcional de módulos, operaciones y dimensiones de tensores.
- **ipywidgets:** controles interactivos al ejecutar el Notebook.

El Notebook también compara tres arquitecturas de ejemplo, visualiza padres y descendientes, y dibuja la mejor arquitectura por generación una vez disponibles los resultados. Las figuras de demostración no representan resultados de entrenamiento.

## Código y documentación

| Archivo | Propósito |
|---|---|
| [Notebook](notebooks/Proyecto_4_GANN_CIFAR10.ipynb) | Documento principal y base de la exposición |
| [ga_cifar10.py](src/ga_cifar10.py) | CNN dinámica, operadores genéticos, fitness y experimentos |
| [visualization.py](src/visualization.py) | Diagramas, trazas y gráficas |
| [test_genetic.py](tests/test_genetic.py) | Pruebas de arquitectura, genética y entrenamiento sintético |
| [requirements.txt](requirements.txt) | Dependencias |

## Ejecutar con GPU en Google Colab

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gaballs05/proyecto-4-gann-cifar10/blob/main/notebooks/Proyecto_4_GANN_CIFAR10.ipynb)

Seleccionar GPU en el menú Entorno de ejecución y ejecutar todas las celdas. El Notebook descarga CIFAR-10 real y ejecuta las dos variantes y la CNN manual por defecto. Al completar, exporta un ZIP con métricas JSON, CSV y gráficas de los modelos realmente evaluados. Las configuraciones visuales previas al entrenamiento no constituyen evidencia de rendimiento.

## Ejecución

```bash
git clone https://github.com/gaballs05/proyecto-4-gann-cifar10.git
cd proyecto-4-gann-cifar10
python -m pip install -r requirements.txt
python -m pytest -q
jupyter notebook notebooks/Proyecto_4_GANN_CIFAR10.ipynb
```

Para el grafo opcional de Torchview, instalar Graphviz en el sistema y comprobar que `dot -V` funciona. La biblioteca Python graphviz por sí sola no instala el ejecutable. No es necesario Graphviz para el diagrama didáctico.

GitHub renderiza Markdown y salidas guardadas, pero no ejecuta los widgets. Abrir el Notebook en Jupyter para interactuar.

El experimento completo puede ejecutarse ejecutando el Notebook (por defecto `RUN_FULL = True`) o con:

```bash
python -m src.ga_cifar10
```

Se guardan resultados en `results/`. La búsqueda con y sin elitismo comprende 100 evaluaciones, más una CNN baseline (505 épocas acumuladas); se recomienda GPU. No se reutilizan los pesos de los padres. El conjunto oficial de prueba no se emplea en la búsqueda. La semilla 42 y particiones fijas ayudan a la reproducibilidad; el hardware puede introducir no determinismo.

## Estado

Código y documentación inicial publicados. Las pruebas están definidas, pendientes de ejecución verificable sobre esta versión. Los resultados experimentales y conclusiones cuantitativas están pendientes del entrenamiento completo con CIFAR-10. No se incluyen métricas simuladas. La probabilidad de mutación se fijó en 15% debido a la ambigüedad del enunciado. Los nombres se agregarán al confirmar el equipo.

## Referencias técnicas

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch](https://pytorch.org/)
- [Torchview](https://github.com/mert-kurttutan/torchview)
- [Matplotlib](https://matplotlib.org/)
- [ipywidgets](https://ipywidgets.readthedocs.io/)
