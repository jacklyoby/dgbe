"""Paired A65 single-factor ablations on all eligible ADBench splits."""
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import run_a65_budget as base
import a65_ablation_train as training

io, methods, np = base.io, base.methods, base.np
OUT = base.HERE / "Result/ADBench57_A65_Ablation_B30"
SCORE = ("full_a65", "energy_only", "neighbor_only")
TRAIN = ("no_anomaly_loss", "uniform_weights", "single_ball", "no_pretraining", "ap_checkpoint")
NAMES = SCORE + TRAIN


def score_checkpoint(index, seed, data, labels, audit, device):
    stem = f"{index:03d}_{seed}"
    meta = io.read(base.previous.ROOT / "test" / (stem + ".json"))
    bundlepath = base.previous.ROOT / meta["bundle"]
    if io.digest(bundlepath) != meta["bundle_sha"]:
        raise ValueError(f"Checkpoint checksum mismatch: {bundlepath}")
    bundle = base.previous.load_bundle(bundlepath)
    if bundle["audit"] != audit:
        raise ValueError(f"Checkpoint split mismatch: {stem}")
    model, ref = bundle["model"], bundle["ref"]
    model.encoder.to(device).eval()
    model.energy.to(device)
    z = methods.encode(model, data["query"], device)
    energy = methods.percentile(methods.energy(model, z), ref["energy_train"])
    neighbors = methods.percentile(methods.knn(z, np.full(len(z), -1), ref), ref["knn_train"])
    a65 = base.original.a65(energy, .75 * energy + .25 * neighbors)
    metrics = {name: io.score_metrics(labels, scores) for name, scores in zip(SCORE, (a65, energy, neighbors))}
    historical = io.read(base.original.ROOT / "a65" / (stem + ".json"))
    control = next(r for r in historical["rows"] if r["method"] == "K3")
    if any(abs(metrics["full_a65"][m] - control[m]) > 1e-12 for m in base.METRICS):
        raise ValueError(f"Historical A65 reproduction failed: {stem}")
    return metrics


def trained_score(name, data, labels, seed, settings, config):
    if name == "no_anomaly_loss":
        config = replace(config, lambda_anomaly=0.)
    if name == "uniform_weights":
        config = replace(config, weight_mode="uniform")
    device = settings["device"]
    model, epochs = training.fit(data, seed, device, settings["protocol"], config, base.AP_CAP, name)
    ref = methods.references(model, methods.encode(model, data["xtr"], device), data["semi_y"], config)
    values = methods.score(model, methods.encode(model, data["query"], device), ref, ["A25"])
    scores = base.original.a65(values["energy_percentile"], values["A25"])
    return dict(**io.score_metrics(labels, scores), **epochs)


def report(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["configuration"], row["dataset"], row["seed"]].append(row)
    families = sorted({r["dataset"] for r in rows})
    datasets, summary, controls = [], [], {}
    for name in NAMES:
        per_family = []
        for family in families:
            row = dict(configuration=name, dataset=family)
            for metric in base.METRICS:
                values = [mean(r[metric] for r in groups[name, family, seed]) for seed in base.SEEDS]
                row[metric] = mean(values)
                row["std_" + metric] = stdev(values)
                if name == "full_a65":
                    controls[family, metric] = row[metric]
                row["full_minus_" + metric] = controls[family, metric] - row[metric]
            per_family.append(row)
        datasets.extend(per_family)
        result = dict(configuration=name, n_datasets=len(families), n_runs=len(rows)//len(NAMES))
        for metric in base.METRICS:
            delta = [r["full_minus_" + metric] for r in per_family]
            result[metric] = mean(r[metric] for r in per_family)
            result["full_minus_" + metric] = mean(delta)
            result["full_wins_" + metric] = sum(d > 1e-12 for d in delta)
            result["full_losses_" + metric] = sum(d < -1e-12 for d in delta)
        summary.append(result)
    for file, records in (("runs", rows), ("by_dataset", datasets), ("summary", summary)):
        fields = list(dict.fromkeys(k for row in records for k in row))
        io.csv_write(OUT / (file + ".csv"), records, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    settings, anchors = base.load_experiment()
    base.audit_plan(settings, anchors)
    jobs, skipped = [], []
    for index, task in enumerate(settings["tasks"]):
        for seed in base.SEEDS:
            anchor = anchors[base.previous.prior.METHOD, task["task_id"], seed]
            if anchor["labeled_anomalies"] == 30:
                jobs.append((index, task, seed, anchor))
                for path in (base.previous.ROOT/"models"/f"{index:03d}_{seed}.pt",
                             base.previous.ROOT/"test"/f"{index:03d}_{seed}.json",
                             base.original.ROOT/"a65"/f"{index:03d}_{seed}.json"):
                    if not path.is_file():
                        raise FileNotFoundError(path)
            else:
                skipped.append(dict(dataset=task["dataset"], task_id=task["task_id"], seed=seed,
                                    labeled_anomalies=anchor["labeled_anomalies"]))
    families = {t["dataset"] for _, t, _, _ in jobs}
    if len(jobs) != 540 or len(families) != 47 or not base.torch.cuda.is_available():
        raise RuntimeError("Expected 540 eligible runs, 47 families and CUDA")
    print(f"{len(jobs)} paired runs x 8 configurations; {len(jobs)*len(TRAIN)} new fits. Output: {OUT}", flush=True)
    if args.check:
        return
    base.torch.set_num_threads(2)
    config = base.full.TrainingConfig(**settings["configuration"])
    manifest = dict(settings, budgets=[30], variants=list(NAMES), runner=io.digest(__file__),
                    trainer=io.digest(training.__file__), eligible_runs=len(jobs))
    with base.previous.prior.previous.locked_directory(OUT, manifest):
        io.csv_write(OUT/"excluded.csv", skipped, list(skipped[0]))
        rows = []
        for index, task, seed, anchor in jobs:
            stem = f"{index:03d}_{seed}"
            paths = {name: OUT/"completed"/name/(stem+".json") for name in NAMES}
            identity = dict(dataset=task["dataset"], task_id=task["task_id"], seed=seed,
                            budget=30, labeled_anomalies=30, split_sha256=anchor["split_sha256"])
            if not all(p.exists() for p in paths.values()):
                data, labels, _, audit = io.prepare(task, seed, task["max_samples"], 30)
                base.full.check_pair(anchor, audit)
                if any(not paths[name].exists() for name in SCORE):
                    metrics = score_checkpoint(index, seed, data, labels, audit, settings["device"])
                    for name, values in metrics.items():
                        io.save(paths[name], dict(identity, configuration=name, **values))
                for name in TRAIN:
                    if not paths[name].exists():
                        print(f"TRAIN {name} {task['task_id']} seed={seed}", flush=True)
                        values = trained_score(name, data, labels, seed, settings, config)
                        io.save(paths[name], dict(identity, configuration=name, **values))
            for name, path in paths.items():
                row = io.read(path)
                if (any(row[k] != v for k, v in identity.items()) or row["configuration"] != name
                    or not all(0 <= row[m] <= 1 for m in base.METRICS)):
                    raise ValueError(f"Invalid saved run: {path}")
                rows.append(row)
        report(rows)


if __name__ == "__main__":
    main()
