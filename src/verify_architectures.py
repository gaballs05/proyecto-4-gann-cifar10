"""Comprueba las arquitecturas publicadas contra las trazas estructurales."""
import json
import random
from pathlib import Path
import torch
from .ga_cifar10 import Chromosome, DynamicCNN, random_chromosome
from .visualization import layer_trace

def verify():
    path=Path(__file__).resolve().parents[1]/"results"/"architecture_trace.json"
    evidence=json.loads(path.read_text())
    rng=random.Random(evidence["seed"])
    for record in evidence["population"]:
        g=random_chromosome(rng)
        assert g==Chromosome(**record["chromosome"])
        rows=layer_trace(g)
        pools=[list(r["output"]) for r in rows if r["type"] in ("MaxPool2d","AvgPool2d")]
        assert pools==record["pool_outputs"]
        assert sum(r["params"] for r in rows)==record["trainable_parameters"]
        assert list(rows[-1]["output"])==record["output"][1:]
    for b in (2,3,4):
        for k in (3,5):
            for p in ("max","avg"):
                g=Chromosome(b,(32,64,32,128),k,p,.25,.001)
                rows=layer_trace(g)
                assert rows[3*b-1]["output"][-2:]==(32//2**b,)*2
                assert rows[-1]["output"]==(10,)
    print("10 individuos y 12 combinaciones verificadas.")

if __name__=="__main__":
    verify()
