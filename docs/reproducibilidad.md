# Reproducibilidad experimental

## Entorno

Python 3.11 o 3.12 recomendado. Instalar dependencias con `python -m pip install -r requirements.txt`. Para el grafo técnico de Torchview, instalar además Graphviz en el sistema y comprobar `dot -V`.

## Ejecución

- [Google Colab](https://colab.research.google.com/github/gaballs05/proyecto-4-gann-cifar10/blob/main/notebooks/Proyecto_4_GANN_CIFAR10.ipynb): seleccionar GPU y ejecutar el notebook.
- Jupyter local: `jupyter notebook notebooks/Proyecto_4_GANN_CIFAR10.ipynb`.
- Pruebas: `python -m pytest -q`.
- Verificación estructural: `python -m src.verify_architectures`.
- Entrenamiento: `python -m src.ga_cifar10` o la sección experimental del notebook.

La ejecución completa comprende 101 evaluaciones de cinco épocas (505 épocas acumuladas). Los resultados se guardan en `results/`. No se usan los datos oficiales de prueba para la búsqueda. La semilla 42 fija la población y la partición; diferencias entre versiones y hardware pueden alterar los resultados. El intervalo de mutación del enunciado es ambiguo; se fijó 0.15 como decisión experimental.

## Evidencia estructural

`architecture_trace.json` contiene la población y las dimensiones medidas en una ejecución local de la misma definición de DynamicCNN y el generador de cromosomas, con PyTorch 2.10.0+cpu. Las figuras SVG se construyeron con esos valores. La verificación del módulo publicado reproduce las formas y recuentos y compara ambos contra el registro. La entrada cero se utiliza exclusivamente para comprobar dimensiones, no para entrenar ni medir accuracy.
