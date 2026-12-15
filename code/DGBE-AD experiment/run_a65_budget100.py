"""Run ADBench A65 only where 100 labeled training anomalies are available."""

import argparse

import run_a65_budget as base


BUDGET = 100
OUT = base.OUT / "B100"
io = base.io
np = base.np


def build_plan(settings, anchors):
    original_plan = base.audit_plan(settings, anchors)
    eligible, skipped, plan = [], [], {}
    for task in settings["tasks"]:
        task_id = task["task_id"]
        audits = [original_plan[50, task_id, seed] for seed in base.SEEDS]
        counts = {audit["train_anomalies"] for audit in audits}
        if len(counts) != 1:
            raise ValueError(f"Expected a fixed stratified training anomaly count: {task_id}")
        available = counts.pop()
        if available < BUDGET:
            skipped.append(dict(task_id=task_id, dataset=task["dataset"],
                                train_anomalies=available, skipped_runs=len(base.SEEDS)))
            continue
        eligible.append(task)
        y = base.original.split_labels(task)
        for seed, audit in zip(base.SEEDS, audits):
            train, _, _ = io.split_indices(y, seed, task["max_samples"])
            marked = np.random.default_rng(seed).choice(train[y[train] == 1], BUDGET, replace=False)
            plan[BUDGET, task_id, seed] = dict(
                audit, labeled_anomalies=BUDGET, labeled_original_rows=marked.tolist(),
            )
    if not eligible:
        raise ValueError("No ADBench subtasks meet budget 100")
    return eligible, skipped, plan


def combined_summaries():
    summaries = [io.read(base.OUT / f"B{budget:02d}" / "summary.json") for budget in base.BUDGETS]
    if [row["requested_budget"] for row in summaries] != list(base.BUDGETS):
        raise ValueError("Unexpected budgets in the existing summaries")
    summary = io.read(OUT / "summary.json")
    summaries.append(summary)
    io.csv_write(base.OUT / "budget_summary.csv", summaries, list(summaries[0]))
    io.save(base.OUT / "budget_summary.json", dict(
        completed_budgets=[row["requested_budget"] for row in summaries], results=summaries,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="audit eligibility without training or writing")
    args = parser.parse_args()
    settings, anchors = base.load_experiment()
    root_manifest = base.OUT / "manifest.json"
    if io.read(root_manifest) != settings:
        raise ValueError(f"Existing experiment inputs differ: {root_manifest}")
    for budget in base.BUDGETS:
        summary = io.read(base.OUT / f"B{budget:02d}" / "summary.json")
        if summary["requested_budget"] != budget or summary["n_runs"] != len(settings["tasks"]) * len(base.SEEDS):
            raise ValueError(f"Incomplete existing summary for budget {budget}")
    eligible, skipped, plan = build_plan(settings, anchors)
    config = base.full.TrainingConfig(**settings["configuration"])
    device = base.torch.device(settings["device"])
    if not base.torch.cuda.is_available() or device.index >= base.torch.cuda.device_count():
        raise RuntimeError(f"Original training device is unavailable: {device}")
    print(f"B100: {len(plan)} runs across {len(eligible)} subtasks and "
          f"{len({t['dataset'] for t in eligible})} datasets; "
          f"{len(skipped) * len(base.SEEDS)} runs skipped. Output: {OUT}", flush=True)
    if args.check:
        print("CHECK passed. No training or output written.", flush=True)
        return
    base.torch.set_num_threads(2)
    lock = base.previous.prior.previous.locked_directory
    extension = dict(budget=BUDGET, eligible_task_ids=[t["task_id"] for t in eligible],
                     skipped=skipped, runner_sha256=io.digest(__file__),
                     original_manifest_sha256=io.digest(root_manifest))
    with lock(base.OUT, settings), lock(OUT, extension):
        io.csv_write(OUT / "skipped_subtasks.csv", skipped,
                     ["task_id", "dataset", "train_anomalies", "skipped_runs"])
        base.run_budget(BUDGET, dict(settings, tasks=eligible), plan, config)
        combined_summaries()


if __name__ == "__main__":
    main()
