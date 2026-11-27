"""Entrenamiento distribuido de CIFAR-10. Cada worker evalúa una CNN real."""
import argparse, json, random, os, time
from pathlib import Path
from dataclasses import asdict
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from .ga_cifar10 import Chromosome, DynamicCNN, random_chromosome, next_generation, load_cifar10, BASELINE

SEED=42
VARIANTS=("elitism","no_elitism")
def write(path, value):
    p=Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value,indent=2))
def read(path):
    return json.loads(Path(path).read_text())
def tuples(x):
    return tuple(tuples(v) for v in x) if isinstance(x,list) else x

def initialize():
    rng=random.Random(SEED)
    pop=[asdict(random_chromosome(rng)) for _ in range(10)]
    write("state/state.json",{v:{"population":pop,"rng":rng.getstate(),"history":[],"individuals":[]} for v in VARIANTS})

def cached_loader(loader,shuffle):
    # Materializar exactamente las imágenes normalizadas una vez, sin cambiar la partición.
    xs,ys=[],[]
    for x,y in DataLoader(loader.dataset,batch_size=256,shuffle=False):
        xs.append(x); ys.append(y)
    return DataLoader(TensorDataset(torch.cat(xs),torch.cat(ys)),batch_size=128,shuffle=shuffle,
        generator=torch.Generator().manual_seed(SEED) if shuffle else None)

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

def aggregate(generation):
    state=read("state/state.json")
    for v in VARIANTS:
        records=[]; paths={}
        for path in Path("evaluations").glob("*/record.json"):
            r=read(path)
            if r["variant"]==v:
                assert r["generation"]==generation and len(r["train_loss"])==5
                records.append(r); paths[r["individual"]]=path.parent/"model.pt"
        records.sort(key=lambda x:x["individual"])
        assert [r["individual"] for r in records]==list(range(1,11))
        s=state[v]
        assert [r["chromosome"] for r in records]==s["population"]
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
    write("state/state.json",state)
    if generation==5:
        for v in VARIANTS:
            write(f"results/{v}.json",{k:state[v][k] for k in ("history","individuals")})

def report():
    import shutil
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .visualization import draw_architecture, plot_fitness, population_table
    results={v:read(f"results/{v}.json") for v in VARIANTS}
    baseline=read("baseline/record.json")
    assert len(baseline["train_loss"])==5 and baseline["variant"]=="baseline"
    results["baseline"]=baseline
    write("results/baseline.json",baseline)
    out=Path("results"); (out/"models").mkdir(exist_ok=True)
    for v in VARIANTS:
        shutil.copy2(f"final_models/{v}.pt",out/"models"/f"{v}.pt")
        assert len(results[v]["history"])==5 and len(results[v]["individuals"])==50
    shutil.copy2("baseline/model.pt",out/"models/baseline.pt")
    fig=plot_fitness(results); fig.savefig(out/"fitness.png",dpi=180,bbox_inches="tight"); plt.close(fig)
    comparison=[]
    for v in VARIANTS:
        h=results[v]["history"]
        pd.DataFrame(h).to_csv(out/f"{v}_generations.csv",index=False)
        population_table(results[v]["individuals"]).to_csv(out/f"{v}_individuals.csv",index=False)
        for r in h:
            fig=draw_architecture(Chromosome(**r["best_chromosome"]),f'{v} | Gen {r["generation"]} | {r["best_accuracy"]:.2f}%')
            fig.savefig(out/f'{v}_generation_{r["generation"]}.png',dpi=150,bbox_inches="tight"); plt.close(fig)
        comparison.append({"model":v,"validation_accuracy":h[-1]["best_accuracy"],"historical_best":max(r["best_accuracy"] for r in h)})
    comparison.append({"model":"baseline","validation_accuracy":baseline["accuracy"],"historical_best":None})
    df=pd.DataFrame(comparison);df.to_csv(out/"comparison.csv",index=False)
    ax=df.plot.bar(x="model",y="validation_accuracy",legend=False,rot=0)
    ax.set(ylabel="Accuracy de validación (%)",ylim=(0,100))
    ax.figure.savefig(out/"comparison.png",dpi=180,bbox_inches="tight");plt.close(ax.figure)
    fig=draw_architecture(BASELINE,"CNN manual");fig.savefig(out/"baseline_architecture.png",dpi=150,bbox_inches="tight");plt.close(fig)
    print(df.to_string(index=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["initialize","worker","aggregate","report"])
    p.add_argument("--variant",default="baseline")
    p.add_argument("--generation",type=int,default=0)
    p.add_argument("--individual",type=int,default=1)
    a=p.parse_args()
    if a.command=="initialize": initialize()
    elif a.command=="worker": worker(a.variant,a.generation,a.individual)
    elif a.command=="aggregate": aggregate(a.generation)
    else: report()
