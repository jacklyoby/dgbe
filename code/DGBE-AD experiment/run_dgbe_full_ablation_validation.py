"""Paired Full ablations on Image30 validation splits at budget 30."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import time
from types import SimpleNamespace

import run_dgbe_full_v013 as full

image30 = full.image30
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'Result/Image30_DGBE_Full_Ablation_Validation_B30'
CONTROL = HERE / 'Result/Image30_DGBE_Full_Latent_Validation_B30'
CONTROL_METHOD = 'DGBE-AD Full latent=8'
DEVICE = 'cuda:0'
METRICS = ('auroc', 'auprc')
VARIANTS = {
    'control': {},
    'radius_0': {'radius_shrinkage': 0.0},
    'radius_0.5': {'radius_shrinkage': 0.5},
    'margin_4': {'margin': 4.0},
    'margin_12': {'margin': 12.0},
    'lambda_0.5': {'lambda_anomaly': 0.5},
    'lambda_2': {'lambda_anomaly': 2.0},
    'trimmed_quantile': {'threshold_mode': 'trimmed_quantile'},
}


def load_inputs():
    reference_path = full.IMAGE30 / 'manifest.json'
    reference = image30.read(reference_path)
    tasks, seeds = reference['tasks'], reference['seeds']
    if (len(tasks), seeds, reference['max_samples']) != (30, [42, 43, 44, 45, 46], 0):
        raise ValueError('Unexpected Image30 reference protocol')
    if set(reference['method_budgets'].values()) != {30}:
        raise ValueError('Expected all Image30 budgets to be 30')
    protocol = image30.read(full.FULL / 'protocol/frozen_protocol_v1.json')
    if protocol['model']['latent_dim'] != 8:
        raise ValueError('Expected Full latent dimension to be 8')
    config = full.TrainingConfig.from_frozen_protocol(
        protocol, margin=8.0, lambda_anomaly=1.0, radius_shrinkage=0.75,
        threshold_mode='quantile', weight_mode='contamination',
    )
    previous = image30.read(CONTROL / 'manifest.json')
    reference_runs = full.IMAGE30 / 'runs.jsonl'
    expected_control = dict(
        budget=30, split_seeds=seeds, device=DEVICE, training=asdict(config),
        protocol=protocol, torch_version=str(full.torch.__version__),
        reference_manifest=image30.digest(reference_path),
        reference_runs=image30.digest(reference_runs),
    )
    for key, value in expected_control.items():
        if previous.get(key) != value:
            raise ValueError(f'Control settings mismatch: {key}')
    for filename, sha in previous['code'].items():
        if image30.digest(filename) != sha:
            raise ValueError(f'Control implementation changed: {filename}')
    controls_path = CONTROL / 'validation_runs.jsonl'
    controls = image30.latest_rows(controls_path)
    reference_rows = image30.latest_rows(reference_runs)
    paired = {}
    for task in tasks:
        task_id = task['task_id']
        source = reference['data_inventory'][task_id]
        stat = Path(task['path']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (source['bytes'], source['mtime_ns']):
            raise ValueError(f'Dataset changed: {task_id}')
        for seed in seeds:
            control = controls[CONTROL_METHOD, task_id, seed]
            if (control['status'], control['latent'], control['requested_budget'],
                    control['metric_split']) != ('OK', 8, 30, 'validation'):
                raise ValueError(f'Invalid control: {task_id}, seed {seed}')
            full.check_pair(reference_rows['DGBE-Lite', task_id, seed], control)
            paired['control', task_id, seed] = control
    settings = dict(expected_control, latent=8, n_balls=3, variants=VARIANTS,
                    control_sha256=image30.digest(controls_path),
                    code={**previous['code'], str(Path(__file__).resolve()): image30.digest(__file__)})
    return tasks, seeds, protocol, config, paired, settings


def summarize(records, tasks, seeds, out):
    rows = []
    completed = set()
    for task in tasks:
        name, task_id = task['dataset'], task['task_id']
        if all((variant, task_id, seed) in records for variant in VARIANTS for seed in seeds):
            completed.add(name)
        control = [records['control', task_id, seed] for seed in seeds]
        for variant in VARIANTS:
            fits = [records[variant, task_id, seed] for seed in seeds
                    if (variant, task_id, seed) in records]
            complete = len(fits) == len(seeds)
            row = dict(dataset=name, variant=variant, completed_seeds=len(fits), expected_seeds=len(seeds))
            for metric in METRICS:
                row[f'mean_validation_{metric}'] = mean(f[metric] for f in fits) if complete else ''
                row[f'std_validation_{metric}'] = stdev(f[metric] for f in fits) if complete else ''
                row[f'delta_{metric}_vs_control'] = (
                    mean(f[metric]-b[metric] for f, b in zip(fits, control)) if complete else ''
                )
            rows.append(row)
    ranking = []
    if completed:
        for variant, overrides in VARIANTS.items():
            points = [r for r in rows if r['variant'] == variant and r['dataset'] in completed]
            ranking.append(dict(variant=variant, overrides=overrides,
                                improved_datasets=sum(r['delta_auroc_vs_control'] > 1e-12 for r in points),
                                declined_datasets=sum(r['delta_auroc_vs_control'] < -1e-12 for r in points),
                                **{f'macro_validation_{m}': mean(r[f'mean_validation_{m}'] for r in points)
                                   for m in METRICS},
                                **{f'delta_{m}_vs_control': mean(r[f'delta_{m}_vs_control'] for r in points)
                                   for m in METRICS}))
    ranking.sort(key=lambda r: (-r['macro_validation_auroc'], -r['macro_validation_auprc'],
                                r['variant'] != 'control', r['variant']))
    complete = len(completed) == len(tasks)
    summary = dict(complete=complete, paired_datasets=len(completed),
                   expected_datasets=len(tasks), seeds=seeds, ranking=ranking,
                   winner=ranking[0]['variant'] if complete else None,
                   completed_candidate_fits=len(records)-len(tasks)*len(seeds),
                   expected_candidate_fits=(len(VARIANTS)-1)*len(tasks)*len(seeds))
    image30.csv_write(out / 'by_dataset_validation.csv', rows, list(rows[0]))
    image30.save(out / 'summary.json', summary)
    return summary


def evaluate(tasks, seeds, protocol, control_config, records, settings, out):
    manifest = out / 'manifest.json'
    if manifest.exists() and image30.read(manifest) != settings:
        raise ValueError('Experiment settings or source files changed since the previous run')
    if not manifest.exists():
        image30.save(manifest, settings)
    log = out / 'validation_runs.jsonl'
    existing = image30.latest_rows(log, repair=True)
    configs = {name: full.TrainingConfig(**dict(asdict(control_config), **overrides))
               for name, overrides in VARIANTS.items() if name != 'control'}
    valid_pairs = {(task['task_id'], seed) for task in tasks for seed in seeds}
    for (name, task_id, seed), row in existing.items():
        if (name not in configs or (task_id, seed) not in valid_pairs
                or row['status'] != 'OK' or row['metric_split'] != 'validation'
                or row['requested_budget'] != 30
                or any(not math.isfinite(row[metric]) for metric in METRICS)):
            raise ValueError(f'Invalid saved result: {name}, {task_id}, {seed}')
        full.check_pair(records['control', task_id, seed], row)
        records[name, task_id, seed] = row
    for task in tasks:
        task_id = task['task_id']
        for seed in seeds:
            pending = [name for name in configs if (name, task_id, seed) not in records]
            if not pending:
                continue
            data, _, _, audit = image30.prepare(task, seed, max_samples=0, budget=30)
            full.check_pair(records['control', task_id, seed], audit)
            validation = dict(data, query=data['xv'])
            for name in pending:
                print(f'RUN {task_id} seed={seed} {name}', flush=True)
                start = time.perf_counter()
                scores, best, stopped = full.fit(validation, seed, DEVICE, protocol, configs[name])
                row = dict(method=name, task_id=task_id, dataset=task['dataset'], seed=seed,
                           status='OK', metric_split='validation', requested_budget=30,
                           latent=8, n_balls=3, best_epoch=best, stopped_epoch=stopped,
                           elapsed_seconds=time.perf_counter()-start, **audit,
                           **image30.score_metrics(data['yv'], scores))
                with log.open('a', encoding='utf8') as handle:
                    handle.write(json.dumps(row, allow_nan=False) + '\n')
                    handle.flush()
                    os.fsync(handle.fileno())
                records[name, task_id, seed] = row
                print(f"DONE AUROC={row['auroc']:.6f} AUPRC={row['auprc']:.6f}", flush=True)
        report = summarize(records, tasks, seeds, out)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Check data and control without training')
    args = parser.parse_args()
    inputs = load_inputs()
    if not full.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if args.check:
        full.run(SimpleNamespace(device=DEVICE, check=True))
        print('CHECK PASSED: 150 paired controls; 7 candidates x 30 datasets x 5 seeds = 1050 new fits.')
        return
    full.torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'RUNNING.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    try:
        evaluate(*inputs, OUTPUT)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
