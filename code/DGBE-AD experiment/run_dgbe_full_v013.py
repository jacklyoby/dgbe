"""Evaluate v0.13 Full against the existing Image30 budget-30 baselines."""
import argparse
from dataclasses import asdict
import importlib.util
import os
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FULL = HERE.parent
REFERENCE = FULL / 'baselines'
IMAGE30 = REFERENCE / 'Result/Image30_12methods_5runs_LiteB30_BaseB30'
OUTPUT = HERE / 'Result/Image30_DGBE_Full_v013_B30'
METHOD = 'DGBE-AD Full'
sys.path.insert(0, str(FULL))
from dgbe_ad.model import DGBEAD, MaskedAutoencoder, ResidualEncoder
from dgbe_ad.training import SemiSupervisedTrainer, TrainingConfig

spec = importlib.util.spec_from_file_location('image30_protocol', REFERENCE / 'image30_benchmark/run.py')
image30 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image30)


def fit(data, seed, device, protocol, config):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=torch.float32)

    x, labels = data['xtr'], data['semi_y']
    unlabeled, anomalies, validation = map(tensor, (x[labels == 0], x[labels == 1], data['xv']))
    model_cfg = protocol['model']
    encoder = ResidualEncoder(x.shape[1], hidden=model_cfg['hidden_dim'],
                              latent=model_cfg['latent_dim'], blocks=model_cfg['residual_blocks'],
                              dropout=model_cfg['dropout'])
    ae = MaskedAutoencoder(encoder).to(device)
    pretrain = protocol['optimization']['pretraining']
    ae.fit(unlabeled, epochs=pretrain['epochs'], batch_size=pretrain['batch_size'],
           mask_rate=pretrain['mask_rate'], lr=pretrain['learning_rate'], seed=seed)
    loss = protocol['loss']
    model = DGBEAD(encoder, variant='full', n_balls=3, tau_e=0.2, seed=seed,
                   lambda_v=loss['lambda_v'], lambda_m=loss['lambda_m'],
                   r_min=config.r_min, eps=loss['eps']).initialize_balls(unlabeled)
    trainer = SemiSupervisedTrainer(model, ae, config, seed=seed)
    trainer.fit(unlabeled, anomalies, validation_num=validation, validation_labels=data['yv'])
    scores = np.concatenate([model.score_samples(tensor(data['query'][i:i+2048])).cpu().numpy()
                             for i in range(0, len(data['query']), 2048)])
    return scores, trainer.best_epoch, trainer.stopped_epoch


def run(args):
    original = image30.read(IMAGE30 / 'manifest.json')
    protocol = image30.read(FULL / 'protocol/frozen_protocol_v1.json')
    config = TrainingConfig.from_frozen_protocol(
        protocol, margin=8.0, lambda_anomaly=1.0, radius_shrinkage=0.75,
        threshold_mode='quantile', weight_mode='contamination',
    )
    tasks, seeds = original['tasks'], original['seeds']
    methods = [m for m in original['methods'] if m != 'DGBE-Lite']
    if (len(tasks), len(methods), seeds, original['max_samples']) != (30, 11, [42, 43, 44, 45, 46], 0):
        raise ValueError('Unexpected Image30 reference protocol')
    if set(original['method_budgets'].values()) != {30}:
        raise ValueError('Reference budgets must all equal 30')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(2)
    old_path = IMAGE30 / 'runs.jsonl'
    old = image30.latest_rows(old_path)
    for task in tasks:
        stat = Path(task['path']).stat()
        source = original['data_inventory'][task['task_id']]
        if (stat.st_size, stat.st_mtime_ns) != (source['bytes'], source['mtime_ns']):
            raise ValueError(f"Dataset changed: {task['dataset']}")
        for seed in seeds:
            reference = old['DGBE-Lite', task['task_id'], seed]
            for method in methods:
                row = old[method, task['task_id'], seed]
                if row['status'] != 'OK' or row['requested_budget'] != 30 or any(
                        row[field] != reference[field] for field in ('split_sha256', 'labeled_original_rows')):
                    raise ValueError(f'Missing or mismatched Image30 baseline: {method}, {seed}, {task["dataset"]}')
            if args.check:
                _, _, _, audit = image30.prepare(task, seed, max_samples=0, budget=30)
                check_pair(reference, audit)
    if args.check:
        print('CHECK PASSED: 30 datasets, 5 matched splits each, 11 baseline methods and budget 30.')
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'RUNNING.lock'
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        evaluate(tasks, seeds, methods, old, old_path, protocol, config, args.device)
    finally:
        lock.unlink()


def check_pair(reference, audit):
    for field in ('split_sha256', 'labeled_original_rows'):
        if reference[field] != audit[field]:
            raise ValueError(f'Split or labels differ from Image30: {field}')


def evaluate(tasks, seeds, methods, old, old_path, protocol, config, device):
    settings = dict(device=device, seeds=seeds, budget=30, training=asdict(config),
                    n_balls=3, protocol=protocol, baseline_sha256=image30.digest(old_path),
                    code={str(path): image30.digest(path) for path in (
                        Path(__file__), Path(image30.__file__), FULL / 'dgbe_ad/model.py',
                        FULL / 'dgbe_ad/training.py', FULL / 'dgbe_ad/protocol.py',
                    )})
    manifest_path = OUTPUT / 'manifest.json'
    if manifest_path.exists() and image30.read(manifest_path) != settings:
        raise ValueError('Inputs changed since the saved run')
    image30.save(manifest_path, settings)
    log = OUTPUT / 'full_runs.jsonl'
    records = image30.latest_rows(log, repair=True)
    comparisons = []
    for task in tasks:
        task_id = task['task_id']
        for seed in seeds:
            key = (METHOD, task_id, seed)
            reference = old['DGBE-Lite', task_id, seed]
            if key in records:
                check_pair(reference, records[key])
                continue
            print(f'RUN {task_id} seed={seed} budget=30', flush=True)
            started = time.perf_counter()
            data, labels, _, audit = image30.prepare(task, seed, max_samples=0, budget=30)
            check_pair(reference, audit)
            scores, best, stopped = fit(data, seed, device, protocol, config)
            row = dict(method=METHOD, task_id=task_id, dataset=task['dataset'], seed=seed,
                       status='OK', requested_budget=30, best_epoch=best, stopped_epoch=stopped,
                       elapsed_seconds=time.perf_counter()-started, **audit,
                       **image30.score_metrics(labels, scores))
            with log.open('a', encoding='utf8') as f:
                import json
                f.write(json.dumps(row, allow_nan=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            records[key] = row
            print(f"DONE AUROC={row['auroc']:.6f} AUPRC={row['auprc']:.6f} {row['elapsed_seconds']:.1f}s",
                  flush=True)
        comparisons.append(compare_dataset(task, seeds, methods, old, records))
        summarize(comparisons, len(tasks))


def compare_dataset(task, seeds, methods, old, records):
    task_id = task['task_id']
    averages = {}
    for method in [METHOD, *methods]:
        source = records if method == METHOD else old
        averages[method] = {metric: statistics.mean(source[method, task_id, s][metric] for s in seeds)
                            for metric in ('auroc', 'auprc')}
    best = max(row['auroc'] for row in averages.values())
    leaders = [method for method, row in averages.items() if best - row['auroc'] <= 1e-12]
    return dict(dataset=task['dataset'], means=averages, auroc_leaders=leaders)


def summarize(comparisons, expected):
    leaders = [row['dataset'] for row in comparisons if METHOD in row['auroc_leaders']]
    full_macro = {metric: statistics.mean(row['means'][METHOD][metric] for row in comparisons)
                  for metric in ('auroc', 'auprc')}
    image30.save(OUTPUT / 'comparison.json', dict(
        complete=len(comparisons) == expected, datasets_scored=len(comparisons),
        datasets_expected=expected, auroc_first_or_tied=len(leaders),
        win_fraction_of_all=len(leaders)/expected, reaches_50_percent=len(leaders)*2 >= expected,
        leading_datasets=leaders, full_macro_scored=full_macro, datasets=comparisons,
    ))
    print(f'PROGRESS {len(comparisons)}/{expected} datasets; AUROC first or tied: {len(leaders)}',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate inputs without training')
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args())
