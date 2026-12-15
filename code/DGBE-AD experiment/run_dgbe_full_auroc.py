"""AUROC validation and locked test on the frozen Image30 splits."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean

import run_dgbe_full_combination as previous
from dgbe_auroc_train import fit
import dgbe_auroc_train

full = previous.full
io = full.image30
ROOT = full.HERE / 'Result/Image30_DGBE_Full_AUROC_B30'
# Each additional trajectory changes one training parameter from B.
VARIANTS = dict(checkpoint=(0.15, 0.0), ranking=(0.15, 0.1),
                slow=(0.075, 0.0), fast=(0.30, 0.0))
METRICS = previous.METRICS


def historical_b(split, pairs, config, reference):
    source = previous.ROOT / split / f'{split}_runs.jsonl'
    rows = io.latest_rows(source)
    result = {}
    for key in pairs:
        row = rows['B', *key]
        if not previous.valid(row) or row['training'] != asdict(config) or row['metric_split'] != split:
            raise ValueError(f'Invalid historical B {split}: {key}')
        full.check_pair(reference['DGBE-Lite', *key], row)
        result[key] = row
    return result


def run_fits(split, variant, policies, pairs, protocol, control, reference, settings):
    beta, weight = VARIANTS[variant]
    config = replace(control, ema_beta=beta)
    out = ROOT / split / (variant + '_' + '_'.join(policies))
    rows = {}
    with previous.locked_directory(out, dict(settings, variant=variant, policies=policies,
                                             training=asdict(config), ranking_weight=weight)):
        for index, (key, task) in enumerate(pairs.items(), 1):
            task_id, seed = key
            dest = out / f'{index:03d}.json'
            if dest.exists():
                record = io.read(dest)
            else:
                print(f'RUN {split} {variant} {index}/{len(pairs)} {task_id} seed={seed}', flush=True)
                data, labels, _, audit = io.prepare(task, seed, max_samples=0, budget=30)
                full.check_pair(reference['DGBE-Lite', *key], audit)
                if split == 'validation':
                    data = dict(data, query=data['xv'])
                    labels = data['yv']
                output, history = fit(data, seed, previous.DEVICE, protocol, config, weight, policies)
                scores = {policy: dict(epoch=epoch, **io.score_metrics(labels, values))
                          for policy, (epoch, values) in output.items()}
                record = dict(task_id=task_id, seed=seed, history=history, scores=scores, **audit)
                io.save(dest, record)
            full.check_pair(reference['DGBE-Lite', *key], record)
            if (record['task_id'], record['seed']) != key or set(record['scores']) != set(policies):
                raise ValueError(f'Invalid result: {dest}')
            rows[key] = record
    return rows


def validation(names, pairs, protocol, config, reference, settings, out):
    baseline = historical_b('validation', pairs, config, reference)
    scores = {'B': baseline}
    diagnostics = {}
    for name in names:
        policies = ['ap', 'roc'] if name == 'checkpoint' else ['ap']
        fits = run_fits('validation', name, policies, pairs, protocol, config, reference, settings)
        policy = 'roc' if name == 'checkpoint' else 'ap'
        scores[name] = {key: row['scores'][policy] for key, row in fits.items()}
        if name == 'checkpoint':
            diagnostics['different_epoch_count'] = sum(
                r['scores']['ap']['epoch'] != r['scores']['roc']['epoch'] for r in fits.values())
            diagnostics['historical_B_replay_max_abs_error'] = {
                m: max(abs(r['scores']['ap'][m] - baseline[k][m]) for k, r in fits.items()) for m in METRICS}
            scores['B'] = {k: r['scores']['ap'] for k, r in fits.items()}
    by_dataset = {}
    macro = {}
    for name, values in scores.items():
        grouped = {}
        for key, row in values.items():
            grouped.setdefault(pairs[key]['dataset'], []).append(row)
        by_dataset[name] = {d: {m: mean(r[m] for r in rows) for m in METRICS} for d, rows in grouped.items()}
        macro[name] = {m: mean(r[m] for r in by_dataset[name].values()) for m in METRICS}
    eligible = [n for n in names if macro[n]['auroc'] - macro['B']['auroc'] >= 0.001
                and macro[n]['auprc'] - macro['B']['auprc'] >= -0.002]
    winner = min(eligible, key=lambda n: (-macro[n]['auroc'], -macro[n]['auprc'], n)) if eligible else 'B'
    deltas = {n: {d: {m: v[m] - by_dataset['B'][d][m] for m in METRICS}
                  for d, v in by_dataset[n].items()} for n in names}
    io.save(out / 'selection.json', dict(winner=winner, macro=macro, by_dataset=by_dataset,
                                         deltas=deltas, diagnostics=diagnostics, eligible=eligible,
                                         manifest=io.digest(out / 'manifest.json')))
    print(f'SELECTED {winner}: {macro[winner]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['validation', 'test'])
    parser.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=['checkpoint'])
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    names = [n for n in VARIANTS if n in args.variants]
    pairs, protocol, configs, reference, *_, source_settings = previous.read_pairs()
    config = configs['B']
    settings = dict(source=source_settings, source_runner=io.digest(previous.__file__),
                    runner=io.digest(__file__), trainer=io.digest(dgbe_auroc_train.__file__),
                    historical_validation=io.digest(previous.ROOT / 'validation/validation_runs.jsonl'))
    suite = ROOT / 'selections' / '_'.join(names)
    suite_settings = dict(settings, variants=names)
    full.torch.set_num_threads(2)
    if args.stage == 'validation':
        if args.check:
            b = historical_b('validation', pairs, config, reference)
            print(f'B validation AUROC={mean(r["auroc"] for r in b.values()):.9f}; '
                  f'{len(pairs)} pairs x {names} = {len(pairs)*len(names)} trajectories')
            return
        with previous.locked_directory(suite, suite_settings):
            validation(names, pairs, protocol, config, reference, settings, suite)
        return
    methods, _ = previous.historical_comparisons(pairs, protocol, configs, reference)
    baseline = historical_b('test', pairs, config, reference)
    def compare(rows):
        return previous.compare(pairs, methods, reference,
                                {(full.METHOD, *key): row for key, row in rows.items()})
    old = previous.leaders(compare(baseline))
    selection_path = suite / 'selection.json'
    if args.check:
        print(f'B test first/tied {len(old)}/30; {len(methods)} baselines; selection exists={selection_path.exists()}')
        return
    selection = io.read(selection_path)
    if (io.read(suite / 'manifest.json') != suite_settings or
            selection['manifest'] != io.digest(suite / 'manifest.json')):
        raise ValueError('Selection inputs changed')
    winner = selection['winner']
    if winner not in ['B', *names]:
        raise ValueError('Unexpected locked candidate')
    rows = baseline
    if winner != 'B':
        policy = 'roc' if winner == 'checkpoint' else 'ap'
        fits = run_fits('test', winner, [policy], pairs, protocol, config, reference, settings)
        rows = {key: row['scores'][policy] for key, row in fits.items()}
    details = compare(rows)
    wins = previous.leaders(details)
    io.save(suite / 'comparison.json', dict(selected=winner, first_or_tied=len(wins), fraction=len(wins)/30,
            reaches_50_percent=len(wins)>=15, gained=sorted(wins-old), lost=sorted(old-wins),
            macro={m: mean(r[m] for r in rows.values()) for m in METRICS}, datasets=details))
    print(f'{winner}: {len(wins)}/30 AUROC first or tied; target reached={len(wins)>=15}')


if __name__ == '__main__':
    main()
