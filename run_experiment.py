"""Run the frozen DGBE-AD Full (A65) experiments and export paper comparisons."""

import argparse
import csv
import importlib
import os
from pathlib import Path
from statistics import mean
import sys


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RESULTS = ROOT / "Result"
ARCHIVES_DEFAULT = ROOT / "archives"
FROZEN_HISTORY = Path("DGBE-ADv0.16/Result/ADBench57_FullGuarded_12methods_B30_S5_cap50000")


def archive_root():
    if archive := os.environ.get("DGBE_ARCHIVE_ROOT"):
        return (ROOT / archive).resolve()
    if not ARCHIVES_DEFAULT.exists() and (ROOT.parent / FROZEN_HISTORY / "manifest.json").is_file():
        return ROOT.parent
    return ARCHIVES_DEFAULT


ARCHIVE = archive_root()
PAPER_DATASETS = (
    "Ionosphere", "breastw", "fault", "InternetAds", "Cardiotocography", "thyroid",
    "SpamBase", "Wilt", "MVTec-AD", "landsat", "satellite", "mnist", "mammography",
    "campaign", "shuttle", "ALOI", "CIFAR10", "FashionMNIST", "smtp", "fraud",
)
PAPER_BASELINES = (
    "MGBOD", "GBDO", "DeepSVDD", "REPEN", "DevNet", "FEAWAD", "PReNet",
    "DeepSAD", "RoSAS", "CAD", "WSAD-DT",
)
SCORING_INPUT = ARCHIVE / "DGBE-ADv0.16.1/Result/Scoring57"
A65_ARCHIVE = ARCHIVE / "DGBE-ADv0.16.1/Result/Scoring57_A65"
BASELINE_ARCHIVE = ARCHIVE / "DGBE-ADv0.16/Result"
A65_OUTPUT = RESULTS / "Scoring57_A65"
ALPHA_OUTPUT = RESULTS / "ADBench57_Full_A65_AlphaSensitivity"
BUDGET_OUTPUT = RESULTS / "ADBench57_Full_A65_Budget"


def configured():
    sys.path.insert(0, str(CODE / "DGBE-AD experiment"))
    import run_scoring57_a65 as score

    score.previous.HISTORY = ARCHIVE / FROZEN_HISTORY
    score.previous.ROOT = score.SOURCE = SCORING_INPUT
    score.ROOT = A65_OUTPUT if complete_a65(A65_OUTPUT) else A65_ARCHIVE
    prior = score.previous.prior
    prior.OUT = RESULTS / "BaselineRuns"
    prior.full.IMAGE30 = ARCHIVE / "DGBE-ADv0.13.2/Result/Image30_12methods_5runs_LiteB30_BaseB30"
    prior.guarded.ROOT = BASELINE_ARCHIVE / prior.guarded.ROOT.name
    prior.guarded.prior.ROOT = BASELINE_ARCHIVE / prior.guarded.prior.ROOT.name
    prior.previous.ROOT = BASELINE_ARCHIVE / prior.previous.ROOT.name
    prior.previous.ablation.OUTPUT = BASELINE_ARCHIVE / prior.previous.ablation.OUTPUT.name
    prior.previous.ablation.CONTROL = BASELINE_ARCHIVE / prior.previous.ablation.CONTROL.name
    prior.previous.historical_test.OUTPUT = BASELINE_ARCHIVE / prior.previous.historical_test.OUTPUT.name
    return score


def complete_a65(root):
    return all((root / "a65" / name).is_file() for name in ("runs.csv", "comparison.json"))


def compare(score, check):
    experiment = score.Experiment()
    source = score.ROOT / "a65/runs.csv"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        runs = [
            {**row, "seed": int(row["seed"]), **{m: float(row[m]) for m in score.METRICS}}
            for row in csv.DictReader(stream)
            if row["method"] == "K3"
        ]
    keys = {(row["dataset"], row["task_id"], row["seed"]) for row in runs}
    expected = {(task["dataset"], task["task_id"], seed)
                for task in experiment.tasks for seed in score.SEEDS}
    if keys != expected or len(runs) != len(expected):
        raise ValueError(f"Incomplete A65 coverage in {source}")
    if set(PAPER_BASELINES) != set(experiment.baselines):
        raise ValueError("Archived baseline method set differs from the paper")
    for directory, names in (("adbench57", experiment.families), ("paper20", PAPER_DATASETS)):
        baseline_runs = [row for (method, _, _), row in experiment.old_rows.items()
                         if method in PAPER_BASELINES and row["dataset"] in names]
        grouped = score.aggregate(baseline_runs + [row for row in runs if row["dataset"] in names])
        methods = (*PAPER_BASELINES, "K3")
        tables = {
            metric: [[name, *(grouped[name][method][metric] for method in methods)] for name in names]
            for metric in score.METRICS
        }
        print(f"{directory}: {len(names)} families, 12 methods; " + ", ".join(
            f"{metric}={mean(row[-1] for row in table):.6f}" for metric,table in tables.items()))
        if check:
            continue
        out = RESULTS / "Comparison" / directory
        out.mkdir(parents=True, exist_ok=True)
        for metric, table in tables.items():
            with (out / f"{metric}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["dataset", *PAPER_BASELINES, "DGBE-AD Full (A65)"])
                for name, *values in table:
                    writer.writerow([name, *(f"{value:.9f}" for value in values)])
                columns = list(zip(*(row[1:] for row in table)))
                writer.writerow(["Macro average", *(f"{mean(column):.9f}" for column in columns)])


def default_adbench_root(score):
    if directory := os.environ.get("DGBE_ADBENCH_ROOT"):
        return (ROOT / directory).resolve()
    packaged_dir = ROOT / "data/adbench"
    if packaged_dir.exists():
        return packaged_dir
    manifest = score.io.read(ARCHIVE / FROZEN_HISTORY / "manifest.json")
    original_dir = Path(manifest["tasks"][0]["path"]).parents[1]
    return original_dir if original_dir.is_dir() else packaged_dir


def dispatch(action, argv):
    help_only = any(option in argv for option in ("-h", "--help"))
    if not help_only:
        manifest = ARCHIVE / FROZEN_HISTORY / "manifest.json"
        if not manifest.is_file():
            raise SystemExit(
                f"Frozen benchmark manifest not found: {manifest}\n"
                "Place the experiment archives under archives/ or set DGBE_ARCHIVE_ROOT. See README.md."
            )
    score = configured()
    if action == "compare":
        parser = argparse.ArgumentParser(prog="run_experiment.py compare", description="Export A65 and 11 historical baselines")
        parser.add_argument("--check", action="store_true", help="validate the historical inputs without writing CSV")
        compare(score, parser.parse_args(argv).check)
        return

    if action == "score":
        score.ROOT = A65_OUTPUT
        module = score
        argv = ["a65", *argv]
    elif action == "baselines":
        module = score.previous.prior
        if not help_only and not any(
            option == "--adbench-root" or option.startswith("--adbench-root=") for option in argv
        ):
            argv = ["--adbench-root", str(default_adbench_root(score)), *argv]
        if not help_only:
            historical_ablation = module.previous.ablation
            bundled = Path(historical_ablation.__file__)
            archived = BASELINE_ARCHIVE.parent / bundled.name
            if score.io.digest(bundled) != score.io.digest(archived):
                raise ValueError(f"Historical source fingerprint differs: {archived}")
            # The lock manifest keys the identical script by its original path.
            historical_ablation.__file__ = str(archived)
    else:
        module = importlib.import_module({
            "ablation": "run_a65_ablation",
            "sensitivity": "run_a65_alpha_sensitivity",
            "budget": "run_a65_budget",
            "budget100": "run_a65_budget100",
        }[action])
        if action == "ablation":
            module.OUT = RESULTS / "ADBench57_A65_Ablation_B30"
            module.base.OUT = BUDGET_OUTPUT
        elif action == "sensitivity":
            module.OUT = ALPHA_OUTPUT
        elif action == "budget":
            module.OUT = BUDGET_OUTPUT
        elif action == "budget100":
            module.OUT = BUDGET_OUTPUT / "B100"
            module.base.OUT = BUDGET_OUTPUT
            if not (BUDGET_OUTPUT / "manifest.json").exists():
                if argv == ["--check"]:
                    module.base.OUT = ARCHIVE / "DGBE-ADv0.16.2/Result/ADBench57_Full_A65_Budget"
                elif not help_only:
                    raise SystemExit("Run 'budget' to complete B=5, 10, 20 and 50 before 'budget100'.")
    sys.argv[:] = [f"run_experiment.py {action}", *argv]
    return module.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=(
        "score", "ablation", "sensitivity", "compare", "baselines", "budget", "budget100",
    ))
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    return dispatch(args.action, args.options)


if __name__ == "__main__":
    sys.exit(main())
