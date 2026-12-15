"""Evaluate DGBE-AD Full (A65) on the frozen ADBench splits at four label budgets."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "DGBE-ADv0.16.1"
sys.path.insert(0, str(SOURCE))

import run_scoring57_a65 as original


previous = original.previous
io, full = original.io, original.full
torch, methods = previous.torch, previous.methods
BUDGETS = (5, 10, 20, 50)
SEEDS = original.SEEDS
METRICS = original.METRICS
METHOD = "DGBE-AD Full (A65)"
AP_CAP = 0.005
OUT = HERE / "Result" / "ADBench57_Full_A65_Budget"


def load_experiment():
    history = previous.HISTORY / "manifest.json"
    scoring = previous.ROOT / "test" / "manifest.json"
    manifest = io.read(history)
    source = io.read(scoring)
    tasks = manifest["tasks"]
    ids = {task["task_id"] for task in tasks}
    families = {task["dataset"] for task in tasks}
    if (len(tasks), len(ids), len(families), tuple(manifest["seeds"]), manifest["budget"]) != (
        121, 121, 57, SEEDS, 30
    ):
        raise ValueError("Unexpected ADBench protocol")
    if [t["max_samples"] for t in tasks if t["max_samples"]] != [50000] * 7:
        raise ValueError("Unexpected original sampling caps")
    if (source["historical_manifest"] != io.digest(history)
        or source["configuration"] != manifest["full_training"]
        or source["protocol"] != manifest["source"]["source_manifest"]["protocol"]):
        raise ValueError("Original A65 protocol differs from the historical manifest")
    for filename, expected in source["code"].items():
        if io.digest(filename) != expected:
            raise ValueError(f"Original scoring implementation changed: {filename}")

    split_runs = previous.HISTORY / "runs.jsonl"
    split_reuse = previous.HISTORY / "reused_runs.json"
    split_digests = {path.name: io.digest(path) for path in (split_runs, split_reuse)}
    if (source["historical_runs"], source["reuse"]) != tuple(split_digests.values()):
        raise ValueError("Original split records changed")
    anchors = io.latest_rows(split_runs)
    anchors.update({(r["method"], r["task_id"], r["seed"]): r for r in io.read(split_reuse)})
    settings = dict(
        method=METHOD, budgets=list(BUDGETS), seeds=list(SEEDS), device=manifest["device"],
        metric_split="test", auprc_definition="average_precision", validation_auprc_cap=AP_CAP,
        configuration=source["configuration"], protocol=source["protocol"], tasks=tasks,
        data_inventory=manifest["data_inventory"], split_record_digests=split_digests,
        original_scoring_manifest_sha256=io.digest(scoring),
        original_a65_sha256=io.digest(original.__file__), runner_sha256=io.digest(__file__),
    )
    return settings, anchors


def audit_plan(settings, anchors):
    plan = {}
    for task in settings["tasks"]:
        task_id = task["task_id"]
        path = Path(task["path"])
        recorded = settings["data_inventory"][task_id]
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (recorded["bytes"], recorded["mtime_ns"]):
            raise ValueError(f"Benchmark file changed: {path}")
        y = original.split_labels(task)
        if len(y) != recorded["rows"] or int(y.sum()) != recorded["anomalies"]:
            raise ValueError(f"Unexpected labels: {path}")
        for seed in SEEDS:
            train, validation, test = io.split_indices(y, seed, task["max_samples"])
            split = np.concatenate((train, [-1], validation, [-1], test))
            split_hash = hashlib.sha256(split.tobytes()).hexdigest()
            anchor = anchors[previous.prior.METHOD, task_id, seed]
            available = train[y[train] == 1]
            historical = np.random.default_rng(seed).choice(
                available, min(30, len(available)), replace=False
            )
            full.check_pair(anchor, dict(split_sha256=split_hash, labeled_original_rows=historical.tolist()))
            if len(available) < 2:
                raise ValueError(f"A65 needs two training anomalies for self-exclusion: {task_id}, {seed}")
            for budget in BUDGETS:
                marked = np.random.default_rng(seed).choice(
                    available, min(budget, len(available)), replace=False
                )
                plan[budget, task_id, seed] = dict(
                    split_sha256=split_hash, train_anomalies=len(available),
                    labeled_anomalies=len(marked), labeled_original_rows=marked.tolist(),
                )
    return plan


def evaluate(task, seed, budget, expected, settings, config):
    data, labels, _, audit = io.prepare(task, seed, task["max_samples"], budget)
    if any(audit[key] != value for key, value in expected.items()):
        raise ValueError("Prepared split or labeled rows differ from the experiment plan")
    device = settings["device"]
    model, epochs = previous.scoring_train.fit(data, seed, device, settings["protocol"], config, AP_CAP)
    train_z = methods.encode(model, data["xtr"], device)
    reference = methods.references(model, train_z, data["semi_y"], config)
    test_z = methods.encode(model, data["query"], device)
    scores = methods.score(model, test_z, reference, ["A25"])
    a65_scores = original.a65(scores["energy_percentile"], scores["A25"])
    return dict(**io.score_metrics(labels, a65_scores), **epochs, **audit)


def report_budget(out, budget, runs):
    groups = defaultdict(list)
    for row in runs:
        groups[row["dataset"], row["seed"]].append(row)
    datasets = []
    for dataset in sorted({row["dataset"] for row in runs}):
        seed_groups = [groups[dataset, seed] for seed in SEEDS]
        row = dict(requested_budget=budget, dataset=dataset, n_subtasks=len(seed_groups[0]))
        for metric in METRICS:
            values = [mean(run[metric] for run in batch) for batch in seed_groups]
            row[metric] = mean(values)
            row[f"std_{metric}"] = stdev(values)
        datasets.append(row)
    summary = dict(
        requested_budget=budget, n_datasets=len(datasets), n_runs=len(runs),
        **{metric: mean(row[metric] for row in datasets) for metric in METRICS},
        capped_runs=sum(row["labeled_anomalies"] < budget for row in runs),
        min_labeled_anomalies=min(row["labeled_anomalies"] for row in runs),
        mean_labeled_anomalies=mean(row["labeled_anomalies"] for row in runs),
    )
    io.csv_write(out / "runs.csv", runs, list(runs[0]))
    io.csv_write(out / "by_dataset.csv", datasets, list(datasets[0]))
    io.save(out / "summary.json", summary)
    print(f"B{budget}: AUROC={summary['auroc']:.8f} AUPRC={summary['auprc']:.8f}", flush=True)


def run_budget(budget, settings, plan, config):
    out = OUT / f"B{budget:02d}"
    rows = []
    for index, task in enumerate(settings["tasks"], start=1):
        for seed in SEEDS:
            task_id = task["task_id"]
            path = out / "completed" / f"{index:03d}_{seed}.json"
            identity = dict(method=METHOD, requested_budget=budget, dataset=task["dataset"],
                            task_id=task_id, seed=seed, metric_split="test")
            expected = plan[budget, task_id, seed]
            if path.exists():
                row = io.read(path)
                if any(row[key] != value for key, value in {**identity, **expected}.items()):
                    raise ValueError(f"Saved run identity or audit mismatch: {path}")
                if not all(0 <= row[metric] <= 1 for metric in METRICS):
                    raise ValueError(f"Invalid saved metrics: {path}")
            else:
                print(f"TRAIN B{budget:02d} {index:03d}/{len(settings['tasks'])} {task_id} "
                      f"seed={seed} labeled={expected['labeled_anomalies']}", flush=True)
                try:
                    row = dict(**identity, **evaluate(task, seed, budget, expected, settings, config))
                    io.save(path, row)
                except Exception:
                    with (OUT / "errors.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(dict(**identity, error=traceback.format_exc())) + "\n")
                    raise
                torch.cuda.empty_cache()
            rows.append(row)
    report_budget(out, budget, rows)


def report_all():
    summaries = []
    for budget in BUDGETS:
        path = OUT / f"B{budget:02d}" / "summary.json"
        if path.exists():
            summaries.append(io.read(path))
    io.csv_write(OUT / "budget_summary.csv", summaries, list(summaries[0]))
    io.save(OUT / "budget_summary.json", dict(
        completed_budgets=[row["requested_budget"] for row in summaries], results=summaries,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, nargs="+", choices=BUDGETS, default=BUDGETS)
    parser.add_argument("--check", action="store_true", help="audit inputs and CUDA without training or writing")
    args = parser.parse_args()
    budgets = sorted(set(args.budget))
    settings, anchors = load_experiment()
    config = full.TrainingConfig(**settings["configuration"])
    device = torch.device(settings["device"])
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        raise RuntimeError(f"Original training device is unavailable: {device}")
    plan = audit_plan(settings, anchors)
    torch.set_num_threads(2)
    print(f"57 datasets, 121 subtasks, seeds {list(SEEDS)}, device {device}. Output: {OUT}", flush=True)
    for budget in budgets:
        labels = [row["labeled_anomalies"] for key, row in plan.items() if key[0] == budget]
        print(f"B{budget}: {len(labels)} runs, {sum(n < budget for n in labels)} capped, "
              f"actual labeled range {min(labels)}-{max(labels)}", flush=True)
    if args.check:
        print("CHECK passed. No training or output written.", flush=True)
        return
    with previous.prior.previous.locked_directory(OUT, settings):
        for budget in budgets:
            run_budget(budget, settings, plan, config)
            report_all()


if __name__ == "__main__":
    main()
