"""Evaluate frozen A65 and abnormal-neighbor counts on the Scoring57 splits."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean
import traceback

import numpy as np

import run_scoring57 as previous

io, full = previous.io, previous.full
ROOT = previous.HERE / "Result/Scoring57_A65"
SOURCE = previous.ROOT
SEEDS = (42, 43, 44, 45, 46)
METRICS = ("auroc", "auprc")
TOL = 1e-12
FOCUS = {"Wilt", "mnist", "CIFAR10", "pendigits", "thyroid", "annthyroid", "cover",
         "http", "optdigits", "fraud", "musk"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def a65(energy, a25):
    return a25 + 1.6 * (a25 - energy)


def distances(query, ids, pool, pool_ids, k):
    index = previous.methods.NearestNeighbors(algorithm="kd_tree").fit(pool)
    distances = []
    used = []
    for start in range(0, len(query), 1024):
        end = start + 1024
        values, neighbors = index.kneighbors(query[start:end], n_neighbors=min(k + 1, len(pool)))
        keep = pool_ids[neighbors] != ids[start:end, None]
        keep &= np.cumsum(keep, axis=1) <= k
        count = keep.sum(axis=1)
        require((count > 0).all(), "No eligible neighbors after self exclusion")
        distances.append((values * keep).sum(axis=1) / count)
        used.append(count)
    return np.concatenate(distances), np.concatenate(used)


def split_labels(task):
    with np.load(task["path"], allow_pickle=False) as source:
        return source["y"].reshape(-1).astype(np.int64)


class Experiment:
    def __init__(self):
        history = previous.HISTORY
        self.manifest = io.read(history / "manifest.json")
        self.tasks = self.manifest["tasks"]
        self.families = sorted({task["dataset"] for task in self.tasks})
        self.baselines = [name for name in self.manifest["methods"] if name != previous.prior.METHOD]
        require(len(self.tasks) == 121 and len(self.families) == 57 and len(self.baselines) == 11
                and tuple(self.manifest["seeds"]) == SEEDS and self.manifest["budget"] == 30,
                "Unexpected benchmark protocol")
        caps = [t for t in self.tasks if t["max_samples"]]
        require(len(caps) == 7 and all(t["max_samples"] == 50000 for t in caps), "Unexpected sampling caps")
        self.old_rows = io.latest_rows(history / "runs.jsonl")
        self.old_rows.update({(r["method"], r["task_id"], r["seed"]): r
                              for r in io.read(history / "reused_runs.json")})
        require(len(self.old_rows) == 7260, "Incomplete baseline results")
        for task in self.tasks:
            stat = Path(task["path"]).stat()
            recorded = self.manifest["data_inventory"][task["task_id"]]
            require((stat.st_size, stat.st_mtime_ns) == (recorded["bytes"], recorded["mtime_ns"]),
                    f'Data file changed: {task["path"]}')
            for seed in SEEDS:
                anchor = self.anchor(task, seed)
                for name in [previous.prior.METHOD, *self.baselines]:
                    row = self.old_rows[name, task["task_id"], seed]
                    require(previous.prior.previous.valid(row), f'Invalid historical score: {name} {task["task_id"]} {seed}')
                    full.check_pair(anchor, row)
        self.old_report = io.read(SOURCE / "test/comparison.json")
        self.fingerprint = {
            "code": io.digest(__file__),
            "a25_comparison": io.digest(SOURCE / "test/comparison.json"),
            "manifests": {phase: io.digest(SOURCE / phase / "manifest.json")
                          for phase in ("screen", "confirm", "test")},
        }
        for phase in ("screen", "confirm", "test"):
            meta = io.read(SOURCE / phase / "manifest.json")
            for key, filename in (("historical_manifest", "manifest.json"),
                                  ("historical_runs", "runs.jsonl"), ("reuse", "reused_runs.json")):
                require(meta[key] == io.digest(history / filename), f'Historical input changed: {filename}')
            for filename, digest in meta["code"].items():
                require(io.digest(filename) == digest, f'Original implementation changed: {filename}')

    def anchor(self, task, seed):
        return self.old_rows[previous.prior.METHOD, task["task_id"], seed]

    def inputs(self, index, task, seed, phase, check_model=False):
        folder = SOURCE / phase
        path = folder / f"{index:03d}_{seed}.json"
        meta = io.read(path)
        scores = folder / meta["scores_file"]
        require(scores == path.with_suffix(".npz") and io.digest(scores) == meta["scores_sha"],
                f"Score file checksum mismatch: {scores}")
        row = next(r for r in meta["rows"] if r["method"] == "A25")
        require((row["task_id"], row["seed"], row["dataset"]) == (task["task_id"], seed, task["dataset"]),
                f"Score identity mismatch: {path}")
        bundle = SOURCE / meta["bundle"]
        require(bundle == SOURCE / "models" / path.with_suffix(".pt").name, f"Wrong bundle path: {path}")
        if check_model:
            require(io.digest(bundle) == meta["bundle_sha"], f"Model checksum mismatch: {bundle}")
        with np.load(scores, allow_pickle=False) as arrays:
            y, energy, saved = (arrays[k] for k in ("y", "energy_percentile", "A25"))
        return path, meta, bundle, row, y, energy, saved

    def check_order(self, task, seed, phase, y, source_y):
        train, validation, test = io.split_indices(source_y, seed, task["max_samples"])
        anchor = self.anchor(task, seed)
        split = np.concatenate((train, [-1], validation, [-1], test))
        require(hashlib.sha256(split.tobytes()).hexdigest() == anchor["split_sha256"],
                "Sample split differs from historical score")
        require(set(anchor["labeled_original_rows"]).issubset(set(train)), "Labeled samples differ")
        indices = test if phase == "test" else validation
        require(np.array_equal(y, source_y[indices]), "Saved label order differs from original split")

    def recompute(self, task, seed, phase, bundle, meta, energy, saved, variants):
        data, _, _, audit = io.prepare(task, seed, task["max_samples"], 30)
        full.check_pair(self.anchor(task, seed), audit)
        state = previous.load_bundle(bundle)
        require(state["audit"] == audit and state["code"] == io.read(SOURCE / phase / "manifest.json")["code"],
                f"Checkpoint audit differs: {bundle}")
        model, ref = state["model"], state["ref"]
        device = self.manifest["device"]
        model.encoder.to(device).eval()
        model.energy.to(device)
        train_z = previous.methods.encode(model, data["xtr"], device)
        query_z = previous.methods.encode(model, data["query" if phase == "test" else "xv"], device)
        query_ids = np.full(len(query_z), -1)
        train_ids = np.arange(len(train_z))
        require(np.array_equal(ref["anomaly_ids"], train_ids[data["semi_y"] == 1])
                and (data["semi_y"][ref["normal_ids"]] == 0).all(),
                "Reference pool identities differ from training labels")
        train_n, train_n_count = distances(train_z, train_ids, ref["normal"], ref["normal_ids"], 3)
        query_n, query_n_count = distances(query_z, query_ids, ref["normal"], ref["normal_ids"], 3)
        details, scores = {}, {}
        for name in ["K3", *variants]:
            k = int(name[1:])
            train_a, actual_train = distances(train_z, train_ids, ref["anomaly"], ref["anomaly_ids"], k)
            query_a, actual_query = distances(query_z, query_ids, ref["anomaly"], ref["anomaly_ids"], k)
            train_knn = np.log((train_n + 1e-8) / (train_a + 1e-8))
            query_knn = np.log((query_n + 1e-8) / (query_a + 1e-8))
            reference = ref["knn_train"] if name == "K3" else train_knn
            scores[name] = .35 * energy + .65 * previous.methods.percentile(query_knn, reference)
            details[name] = dict(train_anomaly_k_min=int(actual_train.min()), query_anomaly_k_min=int(actual_query.min()),
                                 train_normal_k_min=int(train_n_count.min()), query_normal_k_min=int(query_n_count.min()),
                                 fallback_reason="reference_pool_or_self_exclusion" if
                                 min(actual_train.min(), actual_query.min()) < k or
                                 min(train_n_count.min(), query_n_count.min()) < 3 else None)
        error = float(np.max(np.abs(scores["K3"] - a65(energy, saved))))
        require(error <= 1e-10, f"K3 score drift for {task['task_id']} seed {seed}: {error}")
        scores["K3"] = a65(energy, saved)
        return scores, details, error


def aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["method"], row["seed"]), []).append(row)
    per_dataset = {}
    for (dataset, method, _), values in groups.items():
        per_dataset.setdefault(dataset, {}).setdefault(method, []).append(
            {key: mean(row[key] for row in values) for key in METRICS})
    return {d: {m: {key: mean(row[key] for row in values) for key in METRICS}
                for m, values in methods.items()} for d, methods in per_dataset.items()}


def compare_scores(scores, baseline, candidate):
    deltas = [m[candidate]["auroc"] - m[baseline]["auroc"] for m in scores.values()]
    a, b = ({key: mean(m[name][key] for m in scores.values()) for key in METRICS}
            for name in (baseline, candidate))
    return dict(macro=b, delta={key: b[key] - a[key] for key in METRICS},
                improved=sum(x > TOL for x in deltas), declined=sum(x < -TOL for x in deltas),
                tied=sum(abs(x) <= TOL for x in deltas))


def ranked(score, baselines):
    best = max(baselines.values())
    return dict(rank=1 + sum(v > score + TOL for v in baselines.values()),
                sole=score > best + TOL, tied=abs(score - best) <= TOL,
                gap=score-best, best_baseline_auroc=best,
                best_baselines=[name for name, value in baselines.items() if best-value <= TOL])


def test_report(exp, scores, candidate, a65_report):
    rows = []
    confirmation = ROOT / "confirm/selection.json"
    validation_deltas = io.read(confirmation).get("validation_deltas", {}) if a65_report else {}
    for historical in exp.old_report["datasets"]:
        name = historical["dataset"]
        ids = [task["task_id"] for task in exp.tasks if task["dataset"] == name]
        baselines = {m: mean(exp.old_rows[m, tid, seed]["auroc"] for tid in ids for seed in SEEDS)
                     for m in exp.baselines}
        estimates = scores[name]
        require(abs(estimates["A25"]["auroc"] - historical["auroc"]) <= TOL,
                f"A25 AUROC mismatch: {name}")
        before = ranked(estimates["A25"]["auroc"], baselines)
        require((before["sole"], before["tied"]) == (historical["sole"], historical["tied"]),
                f"A25 rank mismatch: {name}")
        result = ranked(estimates[candidate]["auroc"], baselines)
        rows.append(dict(dataset=name, scores=estimates, **result,
                         historical_a25_gap=historical["gap"],
                         confirmation_delta_auroc=validation_deltas.get(name, {}).get(candidate),
                         delta_auroc_vs_A25=estimates[candidate]["auroc"]-estimates["A25"]["auroc"],
                         delta_auroc_vs_A65=estimates[candidate]["auroc"]-estimates["K3"]["auroc"]))
    wins = {r["dataset"] for r in rows if r["sole"] or r["tied"]}
    references = {"A25": set(exp.old_report["sole"] + exp.old_report["tied"])}
    if a65_report:
        references["A65"] = set(a65_report["sole"] + a65_report["tied"])
    require(len(references["A25"]) == 15, "Unexpected A25 first-place count")
    changes = {}
    for name, old in references.items():
        changes[name] = dict(gained=sorted(wins-old), lost=sorted(old-wins), retained=sorted(old&wins),
                             net=len(wins)-len(old))
        require(len(old) + len(wins-old) - len(old-wins) == len(wins), "Ranking accounting mismatch")
    return dict(selected=candidate, count=len(wins), target20=len(wins)>=20, fraction=len(wins)/57,
                sole=[r["dataset"] for r in rows if r["sole"]], tied=[r["dataset"] for r in rows if r["tied"]],
                comparison_vs_A25=compare_scores(scores,"A25",candidate),
                comparison_vs_A65=compare_scores(scores,"K3",candidate), changes=changes, datasets=rows,
                focus=[r for r in rows if r["dataset"] in FOCUS],
                protocol="Original ADBench benchmark re-evaluation")


def select_candidate(scores, names, confirmation):
    results = {name: compare_scores(scores, "K3", name) for name in names}
    eligible = []
    for name, result in results.items():
        auc, ap = (result["delta"][metric] for metric in METRICS)
        passed_auc = auc >= .001 if confirmation else auc > TOL
        passed_coverage = not confirmation or result["improved"] > result["declined"]
        result["passed"] = dict(auroc=passed_auc, auprc=ap >= -.002, coverage=passed_coverage)
        if all(result["passed"].values()):
            eligible.append(name)
    best = min(eligible, key=lambda n: (-results[n]["macro"]["auroc"],
                                        -results[n]["macro"]["auprc"], ("K1","K5").index(n))) if eligible else "K3"
    return best, results


def run(exp, stage, check):
    out = ROOT / stage
    predecessor = {"screen": ROOT / "a65/comparison.json",
                   "confirm": ROOT / "screen/screening.json", "test": ROOT / "confirm/selection.json"}
    needs = predecessor.get(stage)
    phase = {"screen":"screen", "confirm":"confirm"}.get(stage,"test")
    seeds = {"screen":SEEDS[:2], "confirm":SEEDS[2:]}.get(stage,SEEDS)
    print(f"{stage}: {len(exp.tasks)*len(seeds)} units, zero training. Output: {out}", flush=True)
    if needs:
        print(f"Requires: {needs}", flush=True)
    if needs and not needs.exists() and not check:
        raise FileNotFoundError(needs)
    upstream = io.read(needs) if needs and needs.exists() else {}
    if stage == "screen" and upstream.get("target20"):
        print("A65 reached 20/57. No neighbor-count experiment required.")
        return
    variants = {"screen":["K1","K5"], "confirm":[upstream.get("selected","K3")],
                "test":[upstream.get("selected","K3")]}.get(stage,[])
    variants = [n for n in variants if n != "K3"]
    settings = dict(exp.fingerprint, predecessor=io.digest(needs) if needs and needs.exists() else None,
                    stage=stage, seeds=list(seeds), variants=variants)
    if check:
        errors=[]
        for index, task in enumerate(exp.tasks):
            for seed in seeds:
                try:
                    exp.inputs(index, task, seed, phase, check_model=stage != "a65")
                except (OSError,ValueError,KeyError,StopIteration) as exc:
                    errors.append(f'{task["task_id"]} seed={seed}: {exc}')
        require(not errors, "\n".join(errors))
        print("Saved score files and required checkpoint checksums passed.")
        return

    with previous.prior.previous.locked_directory(out, settings):
        if stage in ("confirm","test") and not variants:
            if stage == "confirm":
                io.save(out/"selection.json",dict(selected="K3", reason="No candidate passed screening"))
            else:
                report=io.read(ROOT/"a65/comparison.json")
                report["changes"]["A65"] = dict(gained=[],lost=[],net=0,
                                               retained=sorted(report["sole"]+report["tied"]))
                io.save(out/"comparison.json",dict(report,reason="A65 retained after validation"))
            print("A65/K3 retained. Existing results reused.")
            return
        rows=[]
        for index, task in enumerate(exp.tasks):
            source_y = split_labels(task)
            for seed in seeds:
                dest = out / f"{index:03d}_{seed}.json"
                try:
                    source, meta, bundle, old, y, energy, saved = exp.inputs(
                        index, task, seed, phase, check_model=bool(variants))
                    fingerprint = dict(metadata=io.digest(source), scores=meta["scores_sha"],
                                       model=meta["bundle_sha"])
                    if dest.exists():
                        record=io.read(dest)
                        require(record["source"] == fingerprint, f"Input changed since scoring: {source}")
                        rows.extend(record["rows"])
                        continue
                    exp.check_order(task, seed, phase, y, source_y)
                    fallback, error = {}, None
                    if variants:
                        values, fallback, error = exp.recompute(task, seed, phase, bundle, meta, energy, saved, variants)
                    else:
                        values = {"K3":a65(energy,saved)}
                        if index == min(range(len(exp.tasks)), key=lambda i: exp.manifest["data_inventory"][
                                exp.tasks[i]["task_id"]]["rows"]) and seed == SEEDS[0]:
                            require(io.digest(bundle) == meta["bundle_sha"], f"Model checksum mismatch: {bundle}")
                            _, _, error = exp.recompute(task, seed, phase, bundle, meta, energy, saved, [])
                    values["A25"] = saved
                    scored = [dict(dataset=task["dataset"],task_id=task["task_id"],seed=seed,method=name,
                                   **io.score_metrics(y,v)) for name,v in values.items()]
                    base = scored[-1]
                    require(all(abs(base[m]-old[m])<=TOL for m in METRICS), f"A25 metric mismatch: {source}")
                    io.save(dest,dict(source=fingerprint,rows=scored,fallback=fallback,k3_max_abs_error=error))
                    rows.extend(scored)
                    print(f'DONE {stage} {task["task_id"]} seed={seed}',flush=True)
                except Exception:
                    with (out/"errors.log").open("a",encoding="utf8") as log:
                        log.write(f'{task["task_id"]} seed={seed}\n{traceback.format_exc()}\n')
                    raise
        scores = aggregate(rows)
        require(set(scores) == set(exp.families), "Incomplete dataset coverage")
        io.csv_write(out/"runs.csv",rows,list(rows[0]))
        datasets = [dict(dataset=n,method=m,**values) for n, group in sorted(scores.items())
                    for m, values in group.items()]
        io.csv_write(out/"by_dataset.csv",datasets,list(datasets[0]))
        if stage in ("a65","test"):
            candidate=variants[0] if variants else "K3"
            a65_report=io.read(ROOT/"a65/comparison.json") if variants else None
            report=test_report(exp,scores,candidate,a65_report)
            report["max_k3_score_error"]=max(
                (io.read(f)["k3_max_abs_error"] or 0.
                 for f in out.glob("[0-9][0-9][0-9]_*.json")), default=0.)
            report["selected"]="A65" if stage=="a65" else candidate
            report["a25_macro"]=compare_scores(scores,"A25","A25")["macro"]
            if stage == "a65":
                require(abs(report["a25_macro"]["auroc"]-.8937838900663465)<=TOL, "Historical A25 macro mismatch")
            io.save(out/"comparison.json",report)
            print(f'{report["selected"]}: {report["count"]}/57, target20={report["target20"]}')
        else:
            chosen, results = select_candidate(scores,variants,confirmation=stage=="confirm")
            io.save(out/("screening.json" if stage=="screen" else "selection.json"),
                    dict(selected=chosen, candidates=results, baseline=compare_scores(scores,"K3","K3")["macro"],
                         validation_deltas={dataset:{name: group[name]["auroc"]-group["K3"]["auroc"]
                                                     for name in variants} for dataset,group in scores.items()}))
            print(f"SELECTED {chosen}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("a65","screen","confirm","test"))
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    previous.torch.set_num_threads(2)
    run(Experiment(),args.stage,args.check)


if __name__=="__main__":
    main()
