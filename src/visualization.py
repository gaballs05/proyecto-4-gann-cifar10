"""Diagramas derivados de una pasada real por las capas del modelo."""
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from .ga_cifar10 import DynamicCNN

def layer_trace(genes):
    model = DynamicCNN(genes).eval()
    rows = []
    hooks = []
    for name, module in model.named_modules():
        if not name or list(module.children()):
            continue
        def capture(m, inputs, output, name=name):
            rows.append(dict(name=name, type=type(m).__name__,
                             input=tuple(inputs[0].shape[1:]), output=tuple(output.shape[1:]),
                             params=sum(p.numel() for p in m.parameters()),
                             kernel=getattr(m, "kernel_size", None)))
        hooks.append(module.register_forward_hook(capture))
    try:
        with torch.no_grad():
            model(torch.zeros(1, 3, 32, 32))
    finally:
        for hook in hooks:
            hook.remove()
    return rows

def draw_architecture(genes, title="CNN generada a partir del cromosoma"):
    rows = layer_trace(genes)
    n = genes.blocks
    fig, ax = plt.subplots(figsize=(3.0*(n+2), 4.1))
    ax.set(xlim=(-.5,n+1.5), ylim=(-1.05,1.4))
    ax.axis("off")
    for i in range(n+1):
        ax.annotate("", xy=(i+.67,.45), xytext=(i+.34,.45),
                    arrowprops=dict(arrowstyle="->", color="#65758b", lw=1.5))
    ax.add_patch(Rectangle((-.28,.17),.56,.56,fc="#e5e7eb",ec="#64748b"))
    ax.text(0,-.12,"Entrada RGB\n3 × 32 × 32",ha="center",va="top",fontsize=10)
    for i in range(n):
        conv, relu, pool = rows[3*i:3*i+3]
        c,h,w = pool["output"]
        side=.32+.33*(h/16)
        for offset in reversed(range(3 if c==32 else 5 if c==64 else 7)):
            ax.add_patch(Rectangle((i+1-side/2+offset*.035,.45-side/2+offset*.035),
                                   side,side,fc="#dbeafe",ec="#2563eb",lw=.9))
        ax.text(i+1,1.04,f"Bloque {i+1}",ha="center",weight="bold",color="#1e40af")
        k=conv["kernel"][0]
        ax.text(i+1,-.12,f"{c} filtros | {k} × {k}\nReLU + {pool['type']}\nSalida: {c} × {h} × {w}",
                ha="center",va="top",fontsize=9)
    x=n+1
    ax.add_patch(FancyBboxPatch((x-.30,.16),.60,.58,boxstyle="round,pad=.025",
                               fc="#dcfce7",ec="#15803d"))
    ax.text(x,.45,"10 clases",ha="center",va="center",fontsize=10,weight="bold")
    ax.text(x,-.12,f"AvgPool global\nFlatten + Dropout {genes.dropout:.2f}\nLinear → {rows[-1]['output'][0]} logits",
            ha="center",va="top",fontsize=9)
    params=sum(r["params"] for r in rows)
    fig.suptitle(title,fontsize=15,weight="bold")
    ax.text((n+1)/2,-.89,f"{params:,} parámetros entrenables | LR = {genes.learning_rate:.5g}",
            ha="center",fontsize=10,color="#475569")
    fig.tight_layout()
    return fig

def technical_graph(genes):
    """Requiere torchview y el ejecutable Graphviz dot para renderizar."""
    from torchview import draw_graph
    return draw_graph(DynamicCNN(genes).eval(), input_size=(1,3,32,32),
                      device="cpu", expand_nested=True, depth=3).visual_graph

def population_table(individuals):
    import pandas as pd
    return pd.DataFrame([dict(generation=r["generation"], individual=r["individual"],
                              accuracy=r["accuracy"], **r["chromosome"]) for r in individuals])

def plot_fitness(results):
    fig, axes = plt.subplots(1, 2, figsize=(12,4))
    for name in ("elitism","no_elitism"):
        h = results[name]["history"]
        for ax,key,title in zip(axes,("best_accuracy","average_accuracy"),("Mejor fitness","Fitness promedio")):
            ax.plot([r["generation"] for r in h],[r[key] for r in h],marker="o",label=name)
            ax.set(title=title,xlabel="Generación",ylabel="Accuracy (%)",xticks=[r["generation"] for r in h])
            ax.grid(alpha=.25); ax.legend()
    fig.tight_layout()
    return fig
