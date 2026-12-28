"""Продолжение второй серии на macOS. Запуск из корня через ./run.command."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
WORK = PROJECT / "artifacts/publication"
REPEATS = WORK / "repeats"
LOGS = PROJECT / "logs/repeats"
BOOK = PROJECT / "notebooks/11_seed_stability.ipynb"
SEEDS = json.loads((REPEATS / "design.json").read_text())["seeds"]


def plan():
    import torch
    import pyarrow.parquet as parquet
    options = {
        "full_graph": lambda s: ["repeat_full_graph.py", "--seeds", str(s)],
        "tabnet_full": lambda s: ["hybrids.py", "tabnet", "--runs", f"full:{s}"],
        "tabnet_graph": lambda s: ["hybrids.py", "tabnet", "--runs", f"graph:{s}"],
        "tabnet_control": lambda s: ["hybrids.py", "tabnet", "--runs", f"control:{s}"],
        "tabnet_mlp": lambda s: ["hybrids.py", "tabnet", "--runs", f"mlp:{s}"],
        "lgb_repeated_graph": lambda s: ["hybrids.py", "lightgbm", "--threads", "3", "--runs", f"repeated_graph:{s}"],
    }
    jobs = []
    total = 0
    boundaries = json.loads((WORK/"protocol.json").read_text())["boundaries"]
    expected = boundaries[-1] - boundaries[-3]
    for family in ["cat", "graph", *options]:
        for seed in SEEDS:
            if family == "tabnet_mlp" and seed == 42:
                continue
            total += 1
            name = f"{family}_{seed}"
            path = REPEATS / f"{name}.parquet"
            if path.exists():
                if parquet.read_metadata(path).num_rows != expected or not path.with_suffix(".csv").exists():
                    raise ValueError(f"Проверьте прогнозы и журнал {name}")
                continue
            if family not in options:
                raise FileNotFoundError(f"Нет базового результата {name}. См. artifacts/publication/README.md")
            if family.endswith("_graph") and family != "full_graph":
                if not (REPEATS / f"graph_{seed}.npz").is_file():
                    raise FileNotFoundError(f"Нет векторов графа для seed {seed}")
            checkpoint = path.with_suffix(".resume.pt")
            epoch = 0
            if checkpoint.exists():
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if family == "full_graph":
                    assert saved["seed"] == seed
                    epoch = len(saved["history"])
                else:
                    assert saved["tag"] == f"repeats/{name}"
                    epoch = len(saved["history"]["loss"])
                del saved
            print(f"  {name} — " + (f"сохранено эпох {epoch}" if epoch else "новый запуск"))
            jobs.append((name, options[family](seed)))
    print(f"Готово {total-len(jobs)} из {total}. Осталось {len(jobs)}.")
    return jobs


def train(job):
    name, args = job
    print(f"Начало обучения {name}")
    with (LOGS / f"{name}.log").open("a", encoding="utf-8") as log:
        log.write(time.strftime("\n%Y-%m-%d %H:%M\n"))
        command = [sys.executable, "-u", str(PROJECT/"src"/args[0]), *args[1:]]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{name}] {line.rstrip()}")
            if process.wait() != 0:
                raise RuntimeError(f"Ошибка обучения. См. logs/repeats/{name}.log")
    if not (REPEATS / f"{name}.parquet").is_file():
        raise RuntimeError(f"Не найдены прогнозы {name}")
    print(f"Готово — {name}")


def update_book(complete):
    import nbformat
    from nbclient import NotebookClient
    import pandas as pd

    original = BOOK.read_bytes()
    n = nbformat.reads(original.decode(), as_version=4)
    # При пересчёте отчёта обучение ни в одной из серий не запускается.
    for cell in n.cells:
        if cell.cell_type != "code":
            continue
        for flag in ("RUN_REPEATS", "RETRAIN"):
            if cell.source.startswith(flag + " ="):
                cell.source = flag + " = False\n" + cell.source.partition("\n")[2]
    print("Пересчитываю ноутбук 11 по прогнозам.")
    NotebookClient(n, kernel_name="python3", timeout=900, record_timing=False).execute(cwd=str(PROJECT))
    nbformat.validate(n)
    tables = WORK / "tables"
    results = pd.read_csv(tables/"seed_metrics.csv")
    test = results[results.period=="Тест"]
    assert test.reviews.eq(885).all() and (test.hits+test.false_positives).eq(885).all()
    assert test.groupby("model").seed.nunique().eq(len(SEEDS)).all()
    assert len(results)==len(test)*5 and not results.duplicated(["period","model","seed"]).any()
    if complete:
        assert len(test)==45 and len(results)==225
        assert pd.read_csv(tables/"seed_paired_summary.csv").runs.eq(len(SEEDS)).all()
    if BOOK.read_bytes()!=original:
        raise RuntimeError("Ноутбук был изменён во время расчёта. Повторите команду для пересчёта.")
    temp = BOOK.with_suffix(".new.ipynb")
    nbformat.write(n, temp)
    temp.replace(BOOK)
    print(f"Проверено строк с метриками {len(results)}. Обновлены {BOOK.name} и artifacts/publication/tables/summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Показать очередь без обучения")
    mode.add_argument("--report", action="store_true", help="Обновить только ноутбук и таблицы")
    parser.add_argument("--jobs", type=int, default=2, choices=[1,2,3])
    args = parser.parse_args()
    os.chdir(PROJECT)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS/".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Уже идёт другой запуск. Смотрите logs/repeats.")
        for line in (PROJECT/"requirements.txt").read_text().splitlines():
            if "==" in line:
                name, required = line.split("==")
                if version(name) != required:
                    raise RuntimeError(f"Для восстановления нужна версия {name} {required}")
        jobs = plan()
        if args.check:
            return
        if jobs and not args.report:
            print("Для остановки нажмите Ctrl+C. Повторная команда продолжит с сохранённых эпох.")
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                tasks = [pool.submit(train, job) for job in jobs]
                try:
                    for task in tasks:
                        task.result()
                finally:
                    for task in tasks:
                        task.cancel()
            jobs = plan()
            if jobs:
                raise RuntimeError("Есть незавершённые запуски")
        update_book(not jobs)
        print("Обновлены только готовые серии." if jobs else "Все запуски завершены, результаты проверены.")


if __name__ == "__main__":
    main()
