"""Evaluate DGBE-AD Full (A65) fusion-weight (alpha) sensitivity on frozen ADBench57 test splits.

Grid: alpha in [0.00, 1.00] with uniform step 0.05 (21 settings), 5 seeds each.
Zero retraining: uses the locked Scoring57 test score bundles (.npz) and exact linear
equivalence S(alpha) = (1 - alpha) * P_energy + alpha * P_knn
                     = S_A25 + (4 * alpha - 1) * (S_A25 - P_energy).
"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "DGBE-ADv0.16.1"
sys.path.insert(0, str(SOURCE))

import run_scoring57_a65 as original

io = original.io
SEEDS = original.SEEDS
METRICS = original.METRICS
TOL = original.TOL
ALPHAS = tuple(round(i * 0.05, 2) for i in range(21))
DEFAULT_ALPHA = 0.65
OUT = HERE / "Result" / "ADBench57_Full_A65_AlphaSensitivity"


def alpha_label(alpha):
    return f"A{int(round(alpha * 100)):03d}"


def blended_score(energy, a25, alpha):
    if alpha == 0.0:
        return energy
    if alpha == 0.25:
        return a25
    return a25 + (4.0 * alpha - 1.0) * (a25 - energy)


def evaluate_alpha_grid(exp, check_only=False):
    settings = dict(
        exp.fingerprint,
        script=io.digest(__file__),
        alphas=list(ALPHAS),
        seeds=list(SEEDS),
        phase="test",
    )

    if check_only:
        errors = []
        for index, task in enumerate(exp.tasks):
            for seed in SEEDS:
                try:
                    exp.inputs(index, task, seed, "test", check_model=False)
                except (OSError, ValueError, KeyError, StopIteration) as exc:
                    errors.append(f'{task["task_id"]} seed={seed}: {exc}')
        original.require(not errors, "\n".join(errors))
        print(
            f"CHECK passed: {len(exp.tasks)} subtasks x {len(SEEDS)} seeds "
            f"x {len(ALPHAS)} alphas ({ALPHAS[0]:.2f}..{ALPHAS[-1]:.2f}, step 0.05). "
            f"Output: {OUT}",
            flush=True,
        )
        return

    print(
        f"Alpha sensitivity: 57 families, {len(exp.tasks)} subtasks, {len(SEEDS)} seeds, "
        f"{len(ALPHAS)} alphas (0.00..1.00, step 0.05). Zero training. Output: {OUT}",
        flush=True,
    )

    with original.previous.prior.previous.locked_directory(OUT, settings):
        rows = []
        max_a65_err = 0.0

        for index, task in enumerate(exp.tasks):
            source_y = original.split_labels(task)
            for seed in SEEDS:
                dest = OUT / "cache" / f"{index:03d}_{seed}.json"
                try:
                    source, meta, _, old_a25, y, energy, saved_a25 = exp.inputs(
                        index, task, seed, "test", check_model=False
                    )
                    fingerprint = dict(
                        metadata=io.digest(source),
                        scores=meta["scores_sha"],
                        alphas=list(ALPHAS),
                    )
                    if dest.exists():
                        record = io.read(dest)
                        original.require(
                            record["source"] == fingerprint,
                            f"Input changed since scoring: {source}",
                        )
                        rows.extend(record["rows"])
                        max_a65_err = max(max_a65_err, record["a65_max_abs_error"])
                        continue

                    exp.check_order(task, seed, "test", y, source_y)
                    a65_ref = original.a65(energy, saved_a25)
                    a65_cur = blended_score(energy, saved_a25, DEFAULT_ALPHA)
                    err = float(np.max(np.abs(a65_cur - a65_ref)))
                    original.require(
                        err <= 1e-12,
                        f"A65 equivalence mismatch for {task['task_id']} seed={seed}: {err}",
                    )
                    max_a65_err = max(max_a65_err, err)

                    scored = []
                    for alpha in ALPHAS:
                        values = blended_score(energy, saved_a25, alpha)
                        metrics = io.score_metrics(y, values)
                        if alpha == 0.25:
                            original.require(
                                all(abs(metrics[m] - old_a25[m]) <= TOL for m in METRICS),
                                f"A25 metric mismatch: {source}",
                            )
                        scored.append(
                            dict(
                                dataset=task["dataset"],
                                task_id=task["task_id"],
                                seed=seed,
                                alpha=alpha,
                                method=alpha_label(alpha),
                                **metrics,
                            )
                        )
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    io.save(
                        dest,
                        dict(source=fingerprint, rows=scored, a65_max_abs_error=err),
                    )
                    rows.extend(scored)
                except Exception:
                    with (OUT / "errors.log").open("a", encoding="utf8") as log:
                        log.write(
                            f'{task["task_id"]} seed={seed}\n{traceback.format_exc()}\n'
                        )
                    raise
            if (index + 1) % 10 == 0 or (index + 1) == len(exp.tasks):
                print(
                    f"PROGRESS {index + 1:3d}/{len(exp.tasks)} subtasks scored",
                    flush=True,
                )

        # Aggregate subtasks -> (dataset, alpha, seed) -> (dataset, alpha) -> macro across 57 datasets.
        family_seed = defaultdict(list)
        for row in rows:
            family_seed[row["dataset"], row["alpha"], row["seed"]].append(row)

        per_dataset_seed = {}
        for (dataset, alpha, seed), items in family_seed.items():
            per_dataset_seed[dataset, alpha, seed] = {
                m: mean(item[m] for item in items) for m in METRICS
            }

        datasets = sorted(exp.families)
        original.require(len(datasets) == 57, "Incomplete dataset coverage")

        # Historical baselines per dataset (averaged over subtasks and 5 seeds, matching run_scoring57_a65).
        baselines_by_dataset = {}
        for name in datasets:
            ids = [task["task_id"] for task in exp.tasks if task["dataset"] == name]
            baselines_by_dataset[name] = {
                m: mean(exp.old_rows[m, tid, seed]["auroc"] for tid in ids for seed in SEEDS)
                for m in exp.baselines
            }

        # Per-dataset 5-seed summary.
        by_dataset_rows = []
        dataset_means = defaultdict(dict)
        for name in datasets:
            for alpha in ALPHAS:
                aucs = [per_dataset_seed[name, alpha, s]["auroc"] for s in SEEDS]
                aps = [per_dataset_seed[name, alpha, s]["auprc"] for s in SEEDS]
                mean_auc = mean(aucs)
                mean_ap = mean(aps)
                dataset_means[alpha][name] = dict(auroc=mean_auc, auprc=mean_ap)
                by_dataset_rows.append(
                    dict(
                        dataset=name,
                        alpha=alpha,
                        method=alpha_label(alpha),
                        auroc=mean_auc,
                        std_auroc=stdev(aucs),
                        auprc=mean_ap,
                        std_auprc=stdev(aps),
                    )
                )

        # Per-seed macro across 57 datasets.
        by_seed_rows = []
        seed_macros = defaultdict(list)
        for alpha in ALPHAS:
            for seed in SEEDS:
                s_auc = mean(per_dataset_seed[d, alpha, seed]["auroc"] for d in datasets)
                s_ap = mean(per_dataset_seed[d, alpha, seed]["auprc"] for d in datasets)
                seed_macros[alpha].append(dict(seed=seed, auroc=s_auc, auprc=s_ap))
                by_seed_rows.append(
                    dict(
                        alpha=alpha,
                        method=alpha_label(alpha),
                        seed=seed,
                        macro_auroc=s_auc,
                        macro_auprc=s_ap,
                    )
                )

        # Cross-check against locked A25 and A65 reports if present.
        a25_macro_auc = mean(dataset_means[0.25][d]["auroc"] for d in datasets)
        original.require(
            abs(a25_macro_auc - 0.8937838900663465) <= TOL,
            f"Historical A25 macro AUROC mismatch: {a25_macro_auc}",
        )
        a65_report_path = original.ROOT / "a65" / "comparison.json"
        a65_ref_auc = None
        if a65_report_path.exists():
            a65_ref_auc = io.read(a65_report_path)["comparison_vs_A65"]["macro"]["auroc"]
            a65_cur_auc = mean(dataset_means[DEFAULT_ALPHA][d]["auroc"] for d in datasets)
            original.require(
                abs(a65_cur_auc - a65_ref_auc) <= TOL,
                f"Historical A65 macro AUROC mismatch: {a65_cur_auc} vs {a65_ref_auc}",
            )

        # Final 21-row summary table.
        summary_rows = []
        a65_by_ds = dataset_means[DEFAULT_ALPHA]
        a00_macro_auc = mean(dataset_means[0.0][d]["auroc"] for d in datasets)
        a65_macro_auc = mean(a65_by_ds[d]["auroc"] for d in datasets)
        a65_macro_ap = mean(a65_by_ds[d]["auprc"] for d in datasets)

        for alpha in ALPHAS:
            cur = dataset_means[alpha]
            macro_auc = mean(cur[d]["auroc"] for d in datasets)
            macro_ap = mean(cur[d]["auprc"] for d in datasets)
            s_aucs = [item["auroc"] for item in seed_macros[alpha]]
            s_aps = [item["auprc"] for item in seed_macros[alpha]]

            deltas_vs_a65 = [cur[d]["auroc"] - a65_by_ds[d]["auroc"] for d in datasets]
            sole_count = 0
            tied_count = 0
            for d in datasets:
                rank_info = original.ranked(cur[d]["auroc"], baselines_by_dataset[d])
                sole_count += int(rank_info["sole"])
                tied_count += int(rank_info["tied"])
            first_count = sole_count + tied_count

            summary_rows.append(
                dict(
                    alpha=alpha,
                    method=alpha_label(alpha),
                    macro_auroc=macro_auc,
                    macro_auroc_seed_std=stdev(s_aucs),
                    macro_auprc=macro_ap,
                    macro_auprc_seed_std=stdev(s_aps),
                    delta_auroc_vs_a65=macro_auc - a65_macro_auc,
                    delta_auprc_vs_a65=macro_ap - a65_macro_ap,
                    delta_auroc_vs_a00=macro_auc - a00_macro_auc,
                    first_or_tied_count=first_count,
                    sole_count=sole_count,
                    tied_count=tied_count,
                    first_fraction=first_count / len(datasets),
                    improved_vs_a65=sum(x > TOL for x in deltas_vs_a65),
                    declined_vs_a65=sum(x < -TOL for x in deltas_vs_a65),
                    tied_vs_a65=sum(abs(x) <= TOL for x in deltas_vs_a65),
                )
            )

        best_auroc_row = max(summary_rows, key=lambda r: (r["macro_auroc"], r["macro_auprc"]))
        best_auprc_row = max(summary_rows, key=lambda r: (r["macro_auprc"], r["macro_auroc"]))

        io.csv_write(OUT / "runs.csv", rows, list(rows[0]))
        io.csv_write(OUT / "by_dataset.csv", by_dataset_rows, list(by_dataset_rows[0]))
        io.csv_write(OUT / "by_seed.csv", by_seed_rows, list(by_seed_rows[0]))
        io.csv_write(OUT / "summary.csv", summary_rows, list(summary_rows[0]))
        io.save(
            OUT / "summary.json",
            dict(
                protocol="ADBench57 frozen test split alpha sensitivity (5 seeds)",
                alphas=list(ALPHAS),
                step=0.05,
                default_alpha=DEFAULT_ALPHA,
                seeds=list(SEEDS),
                datasets=len(datasets),
                subtasks=len(exp.tasks),
                max_a65_score_error=max_a65_err,
                verified_a25_macro_auroc=a25_macro_auc,
                verified_a65_macro_auroc=a65_ref_auc,
                best_by_auroc=best_auroc_row,
                best_by_auprc=best_auprc_row,
                summary=summary_rows,
                per_seed={alpha_label(a): seed_macros[a] for a in ALPHAS},
            ),
        )

        print("\nAlpha Sensitivity Summary (57 datasets, 5-seed mean):", flush=True)
        print(
            f"{'alpha':>6s} | {'Macro AUROC':>11s} | {'Seed Std':>8s} | "
            f"{'Macro AUPRC':>11s} | {'First/57':>8s} | {'dAUC vs 0.65':>12s}",
            flush=True,
        )
        print("-" * 70, flush=True)
        for r in summary_rows:
            marker = " *" if r["alpha"] == DEFAULT_ALPHA else ""
            print(
                f"{r['alpha']:6.2f} | {r['macro_auroc']:11.6f} | {r['macro_auroc_seed_std']:8.6f} | "
                f"{r['macro_auprc']:11.6f} | {r['first_or_tied_count']:5d}/57 | "
                f"{r['delta_auroc_vs_a65']:+12.6f}{marker}",
                flush=True,
            )
        print(f"\nSaved results to: {OUT}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify frozen inputs and checksums without writing results.",
    )
    args = parser.parse_args()
    original.previous.torch.set_num_threads(2)
    evaluate_alpha_grid(original.Experiment(), check_only=args.check)


if __name__ == "__main__":
    main()
