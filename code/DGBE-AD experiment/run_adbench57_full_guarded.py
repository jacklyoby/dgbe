"""All 57 standard ADBench dataset families, guarded Full and 11 Image30 baselines."""
import argparse
from collections import Counter
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
import time
import traceback
from types import SimpleNamespace

import run_dgbe_full_guarded as guarded
import dgbe_adbench57_train as trainer

full, io, previous = guarded.full, guarded.io, guarded.previous
sys.path.insert(0, str(full.REFERENCE))
from additional_benchmark.run import discover
from paper_baselines import environment_snapshot, preflight

BUDGET = 30
METHOD = full.METHOD
METRICS = ('auroc', 'auprc')
SIZE_THRESHOLD = 100000
OUT = full.HERE / 'Result'


def inventory(root, cap):
    tasks = discover(SimpleNamespace(adbench_root=root, sources='adbench', datasets=None))
    sizes = {}
    for task in tasks:
        path = Path(task['path'])
        with full.np.load(path, allow_pickle=False) as archive:
            labels = archive['y'].reshape(-1)
        counts = Counter(labels.tolist())
        if set(counts) != {0, 1} or min(counts.values()) < 3:
            raise ValueError(f'Cannot stratify dataset: {path}')
        sizes[task['task_id']] = dict(rows=len(labels), anomalies=counts[1], bytes=path.stat().st_size,
                                      mtime_ns=path.stat().st_mtime_ns)
        task['max_samples'] = cap if len(labels) > SIZE_THRESHOLD else 0
        indices = io.split_indices(labels, 42, task['max_samples'])
        task['available_training_anomalies'] = int(labels[indices[0]].sum())
    return tasks, sizes


def historical_rows(tasks, original, seeds, methods, protocol, configs, anchors):
    pairs = {(t['task_id'], seed): t for t in original['tasks'] for seed in seeds}
    previous.historical_comparisons(pairs, protocol, configs, anchors)
    prior = guarded.prior.historical_b('test', pairs, configs['B'], anchors)
    path = guarded.ROOT / 'test'
    selection = io.read(guarded.ROOT / 'validation/selection.json')
    replay_manifest = io.read(path / 'manifest.json')
    if (selection['selected'] != 'guarded' or replay_manifest['selection'] != selection
            or replay_manifest['ap_cap'] != guarded.CAP
            or replay_manifest['training'] != asdict(configs['B'])):
        raise ValueError('The historical test is not the current guarded configuration')
    control = guarded.prior.historical_b('validation', pairs, configs['B'], anchors)
    planned, _, _ = guarded.plan(pairs, control, anchors)
    filenames = [f'{i:03d}.json' for i in range(1, len(planned)+1)]
    if len(list(path.glob('[0-9][0-9][0-9].json'))) != len(filenames):
        raise ValueError('Incomplete guarded test')
    for (key, target), name in zip(planned.items(), filenames):
        row = io.read(path / name)
        if (row['task_id'], row['seed'], row['epoch']) != (*key, target['epoch']):
            raise ValueError(f'Incorrect guarded replay: {name}')
        full.check_pair(prior[key], row)
        prior[key] = {**prior[key], **row, 'best_epoch': row['epoch']}
    reported = {d['dataset']: d['means'][METHOD] for d in io.read(path / 'comparison.json')['datasets']}
    tasks_by_id = {t['task_id']: t for t in tasks}
    reused = {}
    for task in original['tasks']:
        task_id = task['task_id']
        current = tasks_by_id.get(task_id)
        if (not current or current['path'] != task['path'] or current['max_samples']
                or current['dataset'] != task['dataset']):
            continue
        for metric in METRICS:
            if abs(mean(prior[task_id, seed][metric] for seed in seeds)
                   - reported[task['dataset']][metric]) > 1e-12:
                raise ValueError(f'Historical guarded macro does not reconcile: {task_id}')
        for seed in seeds:
            key = (task_id, seed)
            for name in methods:
                row = prior[key] if name == METHOD else anchors[name, *key]
                if not previous.valid(row):
                    raise ValueError(f'Invalid historical score: {name} {key}')
                if name != METHOD and row['parameters'] != original['parameters'][name]:
                    raise ValueError(f'Incorrect historical parameters: {name} {key}')
                reused[name, *key] = dict(row, method=name, source=current['source'],
                                         dataset=current['dataset'], metric_split='test',
                                         origin='historical_guarded' if name == METHOD else 'historical_image30',
                                         max_samples=0)
    return reused


def report(out, manifest, records):
    complete = io.summarize(out, manifest, records)
    families = {}
    for task in manifest['tasks']:
        families.setdefault(task['dataset'], []).append(task['task_id'])
    datasets = []
    for family, ids in sorted(families.items()):
        groups = {m: [(m, task, seed) for task in ids for seed in manifest['seeds']]
                  for m in manifest['methods']}
        if not all(records.get(k, {}).get('status') == 'OK' for keys in groups.values() for k in keys):
            continue
        scores = {m: {metric: mean(records[k][metric] for k in keys) for metric in METRICS}
                  for m, keys in groups.items()}
        highest = max(s['auroc'] for s in scores.values())
        datasets.append(dict(dataset=family, subtasks=len(ids), means=scores,
                             auroc_leaders=[m for m, s in scores.items() if highest-s['auroc'] <= 1e-12]))
    leaders = [d['dataset'] for d in datasets if METHOD in d['auroc_leaders']]
    io.save(out / 'comparison.json', dict(complete=complete, families_complete=len(datasets),
            families_expected=len(families), full_first_or_tied=len(leaders), full_leading_datasets=leaders,
            reaches_50_percent=2*len(leaders) >= len(families) if complete else None,
            datasets=datasets))
    return complete


def baseline_result(method, data, shared_npz, seed, manifest, log, temp):
    from repaired_runtime import launch_group
    result = []
    def receive(row, scores=None):
        result.append((row, scores))

    source = shared_npz
    if method == 'MGBOD':
        from enhanced_hooks import reduce_features
        xtr, xv, query, details = reduce_features(data['xtr'], data['xv'], data['query'])
        source = temp / 'mgbod.npz'
        full.np.savez(source, **dict(data, xtr=xtr, xv=xv, query=query))
    else:
        details = None
        if not source.exists():
            full.np.savez(source, **data)
    launch_group(method, [dict(candidate='fixed', parameters=manifest['parameters'][method])],
                 source, seed, manifest['device'], manifest['mgbod_device'], log, receive, cache=False)
    if len(result) != 1:
        raise RuntimeError(f'Expected one worker result for {method}')
    row, scores = result[0]
    row = {k: v for k,v in row.items() if k not in ('index', 'score_file')}
    if details is not None:
        row['preprocessing'] = details
    return row, scores


def execute(out, manifest, config, protocol, reused):
    from repaired_runtime import configure, close_all, STOP
    log = out / 'runs.jsonl'
    records = io.latest_rows(log, repair=True)
    if records.keys() & reused.keys():
        raise ValueError('Saved and historical records overlap')
    records.update(reused)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    configure(out, fingerprint, cache_gb=2, max_resident=1)
    full.torch.set_num_threads(2)
    try:
        for task in manifest['tasks']:
            task_id = task['task_id']
            for seed in manifest['seeds']:
                pending = [m for m in manifest['methods']
                           if records.get((m,task_id,seed), {}).get('status') != 'OK']
                if not pending:
                    continue
                data, labels, _, audit = io.prepare(task, seed, task['max_samples'], BUDGET)
                for m in manifest['methods']:
                    old = records.get((m,task_id,seed), {})
                    if old.get('status') == 'OK':
                        full.check_pair(audit, old)
                with tempfile.TemporaryDirectory(prefix='adbench57_') as temp:
                    temp = Path(temp)
                    for method in pending:
                        key = (method,task_id,seed)
                        print(f'RUN {method} {task_id} seed={seed} budget={BUDGET} used={audit["labeled_anomalies"]}', flush=True)
                        started = time.perf_counter()
                        row = dict(method=method, task_id=task_id, source=task['source'],
                                   dataset=task['dataset'], seed=seed, requested_budget=BUDGET,
                                   metric_split='test', origin='new', max_samples=task['max_samples'],
                                   evaluation_mode='transductive_features' if method in io.TRANS else 'inductive',
                                   **audit)
                        try:
                            if method == METHOD:
                                close_all()
                                scores, details = trainer.fit(data, seed, manifest['device'], protocol, config, guarded.CAP)
                                row.update(status='OK', **details)
                            else:
                                result, scores = baseline_result(method, data, temp/'split.npz', seed, manifest,
                                    out/'logs'/'test'/method/f"{task_id.replace('/', '__')}_{seed}.log", temp)
                                row.update(result)
                            if row['status'] == 'OK':
                                row.update(io.score_metrics(labels, scores))
                        except Exception:
                            row.update(status='ERROR', error=traceback.format_exc())
                        finally:
                            if method == METHOD:
                                gc.collect()
                                full.torch.cuda.empty_cache()
                        row['elapsed_seconds'] = time.perf_counter()-started
                        with log.open('a', encoding='utf8') as handle:
                            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                            handle.flush()
                            os.fsync(handle.fileno())
                        records[key] = row
                        print(f"DONE {row['status']} AUROC={row.get('auroc','NA')} AUPRC={row.get('auprc','NA')}", flush=True)
            report(out, manifest, records)
    except KeyboardInterrupt:
        STOP.set()
        print('Interrupted. Rerun to resume.', flush=True)
        return 130
    finally:
        close_all()
        complete = report(out, manifest, records)
    return 0 if complete else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adbench-root', type=Path, default=Path(io.DEFAULT_ADBENCH))
    parser.add_argument('--oversize-cap', type=int, default=50000,
                        help='Stratified row cap for subtasks exceeding 100,000 originals; 0 disables')
    parser.add_argument('--fresh', action='store_true', help='Run all tasks, including historical Image30')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='No training; inventory, reuse, CUDA and baseline checks')
    mode.add_argument('--aggregate-only', action='store_true', help='Refresh outputs without training')
    args = parser.parse_args()
    if args.oversize_cap and not 6 <= args.oversize_cap <= SIZE_THRESHOLD:
        parser.error('--oversize-cap must be 0 or between 6 and 100000')
    original = io.read(full.IMAGE30 / 'manifest.json')
    methods = [m for m in original['methods'] if m != 'DGBE-Lite'] + [METHOD]
    seeds = original['seeds']
    if len(methods) != 12 or seeds != list(range(42,47)) or set(original['method_budgets'].values()) != {BUDGET}:
        raise ValueError('Unexpected Image30 comparison protocol')
    _, protocol, configs, anchors, *_, source = previous.read_pairs()
    config = configs['B']
    tasks, inventory_rows = inventory(args.adbench_root, args.oversize_cap)
    reused = {} if args.fresh else historical_rows(tasks, original, seeds, methods, protocol, configs, anchors)
    n = len(tasks)*len(seeds)*len(methods)
    output = OUT / f"ADBench57_FullGuarded_12methods_B30_S5_cap{args.oversize_cap}{'_fresh' if args.fresh else ''}"
    domains = Counter(t['domain'] for t in tasks)
    families = len({t['dataset'] for t in tasks})
    if domains != {'Classical':47,'CV':61,'NLP':13} or families != 57:
        raise ValueError(f'Unexpected benchmark coverage: {domains}, families={families}')
    print(f'{families} families, {len(tasks)} subtasks {dict(domains)}; {n} fits, {len(reused)} reused, {n-len(reused)} new')
    print('Capped:', ', '.join(t['dataset'] for t in tasks if t['max_samples']) or 'none')
    print('Output:', output)
    if not args.aggregate_only:
        checks = preflight(methods[:-1])
        failed = [r for r in checks if r['status'] != 'READY']
        if failed:
            raise RuntimeError(f'Baseline preflight failed: {failed}')
        if not full.torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        print(f'All {len(checks)} baseline runtimes and CUDA ready.', flush=True)
    if args.check:
        return 0
    manifest = dict(protocol='adbench57_guarded_full_v1', source=source, tasks=tasks,
                    data_inventory=inventory_rows, methods=methods, seeds=seeds, budget=BUDGET,
                    max_samples_for_oversize=args.oversize_cap, oversize_threshold=SIZE_THRESHOLD,
                    device=original['device'], mgbod_device=original['mgbod_device'],
                    parameters={m: original['parameters'][m] for m in methods[:-1]},
                    full_training=asdict(config), full_ap_cap=guarded.CAP, full_n_balls=3,
                    reuse_count=len(reused), reuse_sha256=hashlib.sha256(
                        json.dumps(list(reused.values()), sort_keys=True).encode()).hexdigest(),
                    runtime=environment_snapshot(),
                    baseline_code={name: io.digest(full.REFERENCE / name) for name in (
                        'repaired_runtime.py', 'repaired_worker.py', 'repaired_hooks.py',
                        'fast_paper_worker.py', 'paper_author_worker.py', 'enhanced_hooks.py',
                        'mgbod_cuda_fast_engine.py', 'configs/paper_runtime_paths.json')},
                    code={Path(f).name: io.digest(f) for f in (__file__, trainer.__file__,
                                                               guarded.__file__, discover.__code__.co_filename)})
    with previous.locked_directory(output, manifest):
        if reused:
            io.save(output/'reused_runs.json', list(reused.values()))
        if args.aggregate_only:
            return 0 if report(output, manifest, {**reused, **io.latest_rows(output/'runs.jsonl')}) else 2
        temp_root = OUT / 'ADBench57_FullGuarded_temp'
        temp_root.mkdir(parents=True, exist_ok=True)
        os.environ.update(TEMP=str(temp_root), TMP=str(temp_root))
        tempfile.tempdir = str(temp_root)
        return execute(output, manifest, config, protocol, reused)


if __name__ == '__main__':
    sys.exit(main())
