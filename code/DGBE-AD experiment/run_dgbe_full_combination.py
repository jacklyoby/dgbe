"""Paired radius and threshold experiment for DGBE-AD Full at margin 12."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from statistics import mean
import time

import run_dgbe_full_ablation_validation as ablation
import run_dgbe_full_margin12_test as historical_test

full = ablation.full
image30 = full.image30
ROOT = full.HERE / 'Result/Image30_DGBE_Full_Margin12_Combination_B30'
DEVICE = ablation.DEVICE
METRICS = ('auroc', 'auprc')
TOL = 1e-12
RULE = dict(min_auroc_gain=0.001, max_auprc_loss=0.002, auroc_shortlist_gap=0.001)
FOCUS = ('Wilt', 'PageBlocks', 'Cardiotocography', 'vowels', 'Waveform',
         'satimage-2', 'campaign', 'mammography', 'optdigits', 'shuttle')
EFFECTS = {
    'B-A': ('B', 'A'), 'C-A': ('C', 'A'), 'D-A': ('D', 'A'),
    'D-B': ('D', 'B'), '(D-B)-(C-A)': ('D', 'B', 'C', 'A'),
}


def valid(row):
    return row.get('status') == 'OK' and row.get('requested_budget') == 30 and all(
        isinstance(row.get(m), (float, int)) and -TOL <= row[m] <= 1 + TOL for m in METRICS
    )


def read_pairs():
    tasks, seeds, protocol, control, controls, previous = ablation.load_inputs()
    history = image30.read(ablation.OUTPUT / 'manifest.json')
    if any(history.get(k) != value for k, value in previous.items()):
        raise ValueError('The previous ablation manifest no longer matches its inputs')
    configs = {
        'A': replace(control, margin=12.0),
        'B': replace(control, margin=12.0, radius_shrinkage=0.0),
        'C': replace(control, margin=12.0, threshold_mode='trimmed_quantile'),
        'D': replace(control, margin=12.0, radius_shrinkage=0.0,
                     threshold_mode='trimmed_quantile'),
    }
    pairs = {(task['task_id'], seed): task for task in tasks for seed in seeds}
    if len(pairs) != 150:
        raise ValueError('Expected 150 unique dataset and seed pairs')
    baseline_path = full.IMAGE30 / 'runs.jsonl'
    reference = image30.latest_rows(baseline_path)
    source = ablation.OUTPUT / 'validation_runs.jsonl'
    historical = image30.latest_rows(source)
    reused, issues = {}, []
    for pair in pairs:
        anchor = reference['DGBE-Lite', *pair]
        row = historical.get(('margin_12', *pair), {})
        try:
            if not valid(row) or (row.get('metric_split'), row.get('latent'),
                                  row.get('n_balls')) != ('validation', 8, 3):
                raise ValueError('missing row or invalid status, metrics or settings')
            full.check_pair(anchor, row)
        except (KeyError, ValueError) as exc:
            issues.append(dict(task_id=pair[0], seed=pair[1], reason=str(exc)))
        else:
            reused['A', *pair] = row
    settings = dict(source_manifest=previous, source_rows=image30.digest(source),
                    configurations={group: asdict(config) for group, config in configs.items()},
                    selection_rule=RULE, runner=image30.digest(__file__))
    return pairs, protocol, configs, reference, historical, controls, reused, issues, settings


@contextmanager
def locked_directory(path, manifest):
    path.mkdir(parents=True, exist_ok=True)
    lock = path / 'RUNNING.lock'
    with lock.open('x', encoding='utf8') as handle:
        handle.write(str(os.getpid()))
    try:
        target = path / 'manifest.json'
        if target.exists() and image30.read(target) != manifest:
            raise ValueError(f'Saved experiment inputs differ: {target}')
        if not target.exists():
            image30.save(target, manifest)
        yield
    finally:
        lock.unlink()


def fit_pending(out, split, pending, records, pairs, protocol, configs, reference):
    log = out / f'{split}_runs.jsonl'
    allowed = set(pending)
    for key, row in image30.latest_rows(log, repair=True).items():
        if key not in allowed:
            raise ValueError(f'Unexpected saved task: {key}')
        if row['status'] != 'OK':
            continue
        group, task_id, seed = key
        if not valid(row) or row.get('metric_split') != split or row.get('training') != asdict(configs[group]):
            raise ValueError(f'Invalid saved result: {key}')
        full.check_pair(reference['DGBE-Lite', task_id, seed], row)
        records[key] = row
    remaining = [key for key in pending if key not in records]
    if remaining and not full.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    for index, (group, task_id, seed) in enumerate(remaining, 1):
        print(f'RUN {split} {index}/{len(remaining)} {group} {task_id} seed={seed}', flush=True)
        start = time.perf_counter()
        data, test_labels, _, audit = image30.prepare(pairs[task_id, seed], seed, max_samples=0, budget=30)
        full.check_pair(reference['DGBE-Lite', task_id, seed], audit)
        labels = test_labels
        if split == 'validation':
            data = dict(data, query=data['xv'])
            labels = data['yv']
        scores, best, stopped = full.fit(data, seed, DEVICE, protocol, configs[group])
        row = dict(method=group, task_id=task_id, dataset=pairs[task_id, seed]['dataset'],
                   seed=seed, status='OK', requested_budget=30, metric_split=split,
                   training=asdict(configs[group]), best_epoch=best, stopped_epoch=stopped,
                   elapsed_seconds=time.perf_counter() - start, **audit,
                   **image30.score_metrics(labels, scores))
        with log.open('a', encoding='utf8') as handle:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        records[group, task_id, seed] = row
        print(f"DONE AUROC={row['auroc']:.6f} AUPRC={row['auprc']:.6f}", flush=True)


def changes(values):
    return dict(improved=sum(value > TOL for value in values),
                tied=sum(abs(value) <= TOL for value in values),
                declined=sum(value < -TOL for value in values))


def select_group(macro):
    eligible = [group for group in 'BCD'
                if macro[group]['auroc'] - macro['A']['auroc'] >= RULE['min_auroc_gain']
                and macro[group]['auprc'] - macro['A']['auprc'] >= -RULE['max_auprc_loss']]
    if not eligible:
        return 'A', eligible
    best = max(macro[group]['auroc'] for group in eligible)
    shortlist = [group for group in eligible if best - macro[group]['auroc'] < RULE['auroc_shortlist_gap']]
    return min(shortlist, key=lambda g: (-macro[g]['auprc'], -macro[g]['auroc'], g)), eligible


def validation_report(out, pairs, records, historical, controls):
    by_seed, by_dataset = [], []
    grouped = {}
    for (task_id, seed), task in pairs.items():
        row = dict(task_id=task_id, dataset=task['dataset'], seed=seed)
        for metric in METRICS:
            scores = {g: records[g, task_id, seed][metric] for g in 'ABCD'}
            row.update({f'{g}_{metric}': value for g, value in scores.items()})
            for name, groups in EFFECTS.items():
                row[f'{name}_{metric}'] = math.fsum(scores[g] * sign
                                                    for g, sign in zip(groups, (1, -1, -1, 1)))
        by_seed.append(row)
        grouped.setdefault(task_id, []).append(row)
    columns = list(by_seed[0])[3:]
    for task_id, rows in grouped.items():
        item = dict(task_id=task_id, dataset=rows[0]['dataset'],
                    **{key: mean(row[key] for row in rows) for key in columns})
        for name in EFFECTS:
            counts = changes([row[f'{name}_auroc'] for row in rows])
            item.update({f'{name}_seeds_{key}': value for key, value in counts.items()})
        if item['dataset'] in FOCUS:
            for method in ('radius_0', 'trimmed_quantile'):
                item[f'historical_{method}_validation_auroc_delta_vs_margin8'] = mean(
                    historical[method, task_id, row['seed']]['auroc']
                    - controls['control', task_id, row['seed']]['auroc'] for row in rows
                ) if all((method, task_id, row['seed']) in historical for row in rows) else None
        by_dataset.append(item)
    macro = {g: {m: mean(row[f'{g}_{m}'] for row in by_dataset) for m in METRICS} for g in 'ABCD'}
    winner, eligible = select_group(macro)
    effects = {name: dict(**{m: mean(row[f'{name}_{m}'] for row in by_dataset) for m in METRICS},
                          **changes([row[f'{name}_auroc'] for row in by_dataset])) for name in EFFECTS}
    image30.csv_write(out / 'by_seed_validation.csv', by_seed, list(by_seed[0]))
    fields = list(dict.fromkeys(key for row in by_dataset for key in row))
    image30.csv_write(out / 'by_dataset_validation.csv', by_dataset, fields)
    image30.save(out / 'summary.json', dict(macro=macro, effects=effects, eligible=eligible,
                 selected=winner, focus=[row for row in by_dataset if row['dataset'] in FOCUS]))
    return winner


def historical_comparisons(pairs, protocol, configs, reference):
    manifest = image30.read(historical_test.OUTPUT / 'manifest.json')
    if (manifest['training'] != asdict(configs['A']) or manifest['protocol'] != protocol
            or manifest['budget'] != 30 or manifest['n_balls'] != 3
            or manifest['seeds'] != sorted({seed for _, seed in pairs})
            or manifest['baseline_sha256'] != image30.digest(full.IMAGE30 / 'runs.jsonl')):
        raise ValueError('Historical margin=12 test protocol mismatch')
    methods = [m for m in image30.read(full.IMAGE30 / 'manifest.json')['methods'] if m != 'DGBE-Lite']
    if len(set(methods)) != 11:
        raise ValueError('Expected 11 different baselines')
    prior = image30.latest_rows(historical_test.OUTPUT / 'full_runs.jsonl')
    for pair in pairs:
        anchor = reference['DGBE-Lite', *pair]
        for method, source in [(m, reference) for m in methods] + [(full.METHOD, prior)]:
            row = source[method, *pair]
            if not valid(row):
                raise ValueError(f'Invalid historical test score: {method}, {pair}')
            full.check_pair(anchor, row)
    return methods, prior


def compare(pairs, methods, reference, records):
    results = []
    for task_id in dict.fromkeys(key[0] for key in pairs):
        seeds = [seed for name, seed in pairs if name == task_id]
        item = full.compare_dataset(pairs[task_id, seeds[0]], seeds, methods, reference, records)
        means = item['means']
        baseline = max(means[m]['auroc'] for m in methods)
        item.update(best_baseline_auroc=baseline,
                    best_baselines=[m for m in methods if baseline - means[m]['auroc'] <= TOL],
                    full_minus_best_baseline=means[full.METHOD]['auroc'] - baseline)
        results.append(item)
    return results


def leaders(rows):
    return {row['dataset'] for row in rows if full.METHOD in row['auroc_leaders']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validation', 'test'))
    parser.add_argument('--check', action='store_true', help='Check and list tasks without training')
    args = parser.parse_args()
    pairs, protocol, configs, reference, historical, controls, records, issues, settings = read_pairs()
    validation = ROOT / 'validation'
    selection_path = validation / 'selection.json'
    if args.stage == 'validation':
        pending = [('A', *pair) for pair in pairs if ('A', *pair) not in records]
        pending += [(g, *pair) for g in 'BCD' for pair in pairs]
        print(json.dumps(dict(reused_A=len(records), rerun_A=issues,
                              unique_new_tasks={g: sum(k[0] == g for k in set(pending)) for g in 'ABCD'}),
                         ensure_ascii=False), flush=True)
        if args.check:
            for pair, task in pairs.items():
                _, _, _, audit = image30.prepare(task, pair[1], max_samples=0, budget=30)
                full.check_pair(reference['DGBE-Lite', *pair], audit)
            if not issues:
                print({metric: mean(row[metric] for row in records.values()) for metric in METRICS})
            return
        full.torch.set_num_threads(2)
        with locked_directory(validation, settings):
            fit_pending(validation, 'validation', pending, records, pairs, protocol, configs, reference)
            winner = validation_report(validation, pairs, records, historical, controls)
            image30.save(selection_path, dict(group=winner, training=asdict(configs[winner]),
                         validation_manifest=image30.digest(validation / 'manifest.json')))
            print(f'SELECTED {winner}', flush=True)
        return

    methods, prior = historical_comparisons(pairs, protocol, configs, reference)
    old = compare(pairs, methods, reference, prior)
    old_leaders = leaders(old)
    print(f'Historical A: {len(old_leaders)}/30 AUROC first or tied', flush=True)
    if not selection_path.exists():
        if args.check:
            print('No locked configuration. Test entry has no runnable tasks yet.')
            return
        raise ValueError('Complete validation before running test')
    selection = image30.read(selection_path)
    winner = selection['group']
    manifest = validation / 'manifest.json'
    if (image30.read(manifest) != settings or selection['validation_manifest'] != image30.digest(manifest)
            or winner not in configs or selection['training'] != asdict(configs[winner])):
        raise ValueError('Locked validation selection does not match current experiment')
    pending = [(winner, *pair) for pair in pairs] if winner != 'A' else []
    print(f'Locked {winner}: {len(set(pending))} unique test fits', flush=True)
    if args.check:
        return
    out = ROOT / 'test'
    with locked_directory(out, dict(experiment=settings, selection=selection,
                          historical_test_rows=image30.digest(historical_test.OUTPUT / 'full_runs.jsonl'))):
        if pending:
            full.torch.set_num_threads(2)
            records = {}
            fit_pending(out, 'test', pending, records, pairs, protocol, configs, reference)
            prior = {(full.METHOD, task_id, seed): row for (_, task_id, seed), row in records.items()}
        current = compare(pairs, methods, reference, prior)
        old_gaps = {row['dataset']: -row['full_minus_best_baseline'] for row in old}
        for row in current:
            row['historical_A_test_gap_to_baseline'] = old_gaps[row['dataset']]
        wins = leaders(current)
        image30.save(out / 'comparison.json',
                     dict(evaluation='original Image30 benchmark re-evaluation', selected=winner,
                          macro={m: mean(row['means'][full.METHOD][m] for row in current) for m in METRICS},
                          datasets_expected=len(current), first_or_tied=len(wins),
                          sole_first=[r['dataset'] for r in current if r['auroc_leaders'] == [full.METHOD]],
                          tied_first=[r['dataset'] for r in current if r['dataset'] in wins
                                      and len(r['auroc_leaders']) > 1],
                          historical_first_or_tied=len(old_leaders), newly_first=sorted(wins - old_leaders),
                          lost_first=sorted(old_leaders - wins), net_change=len(wins) - len(old_leaders),
                          reaches_50_percent=len(wins) >= 15, datasets=current))
        print(f'RESULT {len(wins)}/30 AUROC first or tied; reaches 50%: {len(wins) >= 15}', flush=True)


if __name__ == '__main__':
    main()


