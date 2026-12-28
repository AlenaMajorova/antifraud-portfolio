"""Последовательно обучить классификаторы на новых векторах GraphSAGE."""
import argparse
from pathlib import Path
import subprocess
import sys
import os
import time
import json

HERE = Path(__file__).parent.resolve()
OUT = HERE.parent/"artifacts/publication/repeats"
seeds = json.loads((OUT/"design.json").read_text())["seeds"]


def run(kind,wait):
    threads=1 if kind=="tabnet" else 3
    for seed in seeds:
        tag = ("tabnet_graph" if kind=="tabnet" else "lgb_repeated_graph") + f"_{seed}"
        if (OUT/f"{tag}.parquet").exists():
            continue
        graph=OUT/f"graph_{seed}.npz"
        if wait:
            print("Ожидание",graph,flush=True)
            while not graph.exists():
                time.sleep(30)
        if not graph.is_file():
            raise FileNotFoundError("Сначала выполните repeat_graph.py")
        option = "graph" if kind=="tabnet" else "repeated_graph"
        print("Старт",kind,seed,flush=True)
        subprocess.run([sys.executable,"-u",str(HERE/"hybrids.py"),kind,"--threads",str(threads),
                        "--runs", f"{option}:{seed}"],check=True,env={**os.environ,"OMP_NUM_THREADS":str(threads)})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["tabnet","lightgbm"])
    parser.add_argument("--wait", action="store_true", help="Ожидать готовности векторов при одновременном запуске с repeat_graph.py")
    args=parser.parse_args()
    run(args.kind,args.wait)
