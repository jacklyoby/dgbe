"""Validate and test AUPRC-guarded AUROC checkpoint replay."""
import argparse
from dataclasses import asdict
from statistics import mean

import run_dgbe_full_auroc as prior
import dgbe_auroc_guarded_train as trainer

full, io, previous = prior.full, prior.io, prior.previous
ROOT = full.HERE / 'Result/Image30_DGBE_Full_AUROC_Guarded_B30'
CAP, MIN_GAIN, MAX_LOSS = 0.005, 0.001, 0.002
METRICS = ('auroc', 'auprc')


def plan(pairs, baseline, reference):
    path = prior.ROOT / 'validation/checkpoint_ap_roc'
    manifest = io.read(path / 'manifest.json')
    if manifest['trainer'] != io.digest(prior.dgbe_auroc_train.__file__):
        raise ValueError('Historical trainer differs from the trajectory manifest')
    targets, digests, estimated = {}, {}, {m: [] for m in METRICS}
    for index, key in enumerate(pairs, 1):
        source = path / f'{index:03d}.json'
        row = io.read(source)
        digests[source.name] = io.digest(source)
        anchor = baseline[key]
        if (row['task_id'], row['seed']) != key or any(
                abs(row['scores']['ap'][m] - anchor[m]) > 1e-12 for m in METRICS):
            raise ValueError(f'Historical AP result differs: {key}')
        full.check_pair(reference['DGBE-Lite', *key], row)
        epoch = row['scores']['ap']['epoch']
        old = next(r for r in row['history'] if r['epoch'] == epoch)
        picked = max((r for r in row['history']
                      if r['validation_auprc'] >= old['validation_auprc'] - CAP),
                     key=lambda r: (r['validation_auroc'], r['validation_auprc'], -r['epoch']))
        for m in METRICS:
            estimated[m].append(picked[f'validation_{m}'] - old[f'validation_{m}'])
        if picked['epoch'] != epoch:
            targets[key] = dict(epoch=picked['epoch'], ap_epoch=epoch, stopped=len(row['history']),
                                validation={m: picked[f'validation_{m}'] for m in METRICS})
    return targets, digests, {m: mean(v) for m, v in estimated.items()}


def replay(split, out, targets, pairs, protocol, config, reference, historical, settings):
    results = dict(historical)
    with previous.locked_directory(out, settings):
        for index, (key, target) in enumerate(targets.items(), 1):
            path = out / f'{index:03d}.json'
            if path.exists():
                record = io.read(path)
            else:
                if not full.torch.cuda.is_available():
                    raise RuntimeError('CUDA unavailable')
                task_id, seed = key
                print(f'RUN {split} {index}/{len(targets)} {task_id} seed={seed} epoch={target["epoch"]}', flush=True)
                data, labels, _, audit = io.prepare(pairs[key], seed, max_samples=0, budget=30)
                full.check_pair(reference['DGBE-Lite', *key], audit)
                if split == 'validation':
                    data = dict(data, query=data['xv'])
                    labels = data['yv']
                outputs, history = trainer.fit(data, seed, previous.DEVICE, protocol, config, target['epoch'])
                ap_epoch, ap_scores = outputs['ap']
                epoch, scores = outputs['roc']
                actual = history[epoch - 1]
                ap = io.score_metrics(labels, ap_scores)
                if (ap_epoch != target['ap_epoch'] or len(history) != target['stopped'] or
                        any(abs(actual[f'validation_{m}'] - target['validation'][m]) > 1e-10
                            or abs(ap[m] - historical[key][m]) > 1e-10 for m in METRICS)):
                    raise ValueError(f'Replay diverged from original trajectory: {key}')
                record = dict(task_id=task_id, seed=seed, epoch=epoch, **audit,
                              **io.score_metrics(labels, scores))
                io.save(path, record)
            full.check_pair(reference['DGBE-Lite', *key], record)
            if (record['task_id'], record['seed'], record['epoch']) != (*key, target['epoch']):
                raise ValueError(f'Invalid saved replay: {path}')
            results[key] = record
            print(f'DONE {index}/{len(targets)} AUROC={record["auroc"]:.6f}', flush=True)
    return results


def macro(rows):
    return {m: mean(row[m] for row in rows.values()) for m in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validation', 'test'))
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    pairs, protocol, configs, reference, *_, source = previous.read_pairs()
    config = configs['B']
    control = prior.historical_b('validation', pairs, config, reference)
    targets, digests, estimated = plan(pairs, control, reference)
    settings = dict(source=source, training=asdict(config), trajectories=digests,
                    runner=io.digest(__file__), trainer=io.digest(trainer.__file__),
                    ap_cap=CAP, min_auc_gain=MIN_GAIN, max_ap_loss=MAX_LOSS)
    print(f'{len(pairs)} paired splits; {len(targets)} changed checkpoints; '
          f'{len(pairs)-len(targets)} reused; offline validation estimates={estimated}', flush=True)
    selection_path = ROOT / 'validation' / 'selection.json'
    if args.check and args.stage == 'validation':
        return
    full.torch.set_num_threads(2)
    if args.stage == 'validation':
        candidate = replay('validation', ROOT / 'validation', targets, pairs, protocol,
                           config, reference, control, settings)
        baseline, new = macro(control), macro(candidate)
        delta = {m: new[m] - baseline[m] for m in METRICS}
        selected = delta['auroc'] >= MIN_GAIN and delta['auprc'] >= -MAX_LOSS
        by_dataset = {}
        for key, task in pairs.items():
            by_dataset.setdefault(task['dataset'], []).append(key)
        io.save(selection_path, dict(selected='guarded' if selected else 'B', baseline=baseline,
                 candidate=new, delta=delta, changed_checkpoints=len(targets),
                 manifest=io.digest(ROOT / 'validation' / 'manifest.json'),
                 by_dataset={d: {m: mean(candidate[k][m]-control[k][m] for k in keys)
                                 for m in METRICS} for d, keys in by_dataset.items()}))
        print(f'SELECTED {"guarded" if selected else "B"}; validation delta={delta}')
        return
    methods, _ = previous.historical_comparisons(pairs, protocol, configs, reference)
    control_test = prior.historical_b('test', pairs, config, reference)
    if not selection_path.exists() and args.check:
        print('No selection yet. Test fits are locked until validation completes.')
        return
    selection = io.read(selection_path)
    if (io.read(ROOT / 'validation' / 'manifest.json') != settings or
            selection['manifest'] != io.digest(ROOT / 'validation' / 'manifest.json') or
            selection['selected'] not in ('guarded', 'B')):
        raise ValueError('Validation selection does not match current inputs')
    selected = selection['selected']
    print(f'LOCKED {selected}; test replays={len(targets) if selected=="guarded" else 0}')
    if args.check:
        return
    test = control_test
    if selected == 'guarded':
        source_path = previous.ROOT / 'test/test_runs.jsonl'
        test = replay('test', ROOT / 'test', targets, pairs, protocol, config, reference,
                      control_test, dict(settings, selection=selection, control_test=io.digest(source_path)))
    def compare(rows):
        return previous.compare(pairs, methods, reference,
                                {(full.METHOD, *k): value for k, value in rows.items()})
    before = previous.leaders(compare(control_test))
    datasets = compare(test)
    wins = previous.leaders(datasets)
    io.save(ROOT / 'test' / 'comparison.json', dict(selected=selected, macro=macro(test),
             datasets=datasets, first_or_tied=len(wins), fraction=len(wins)/len(datasets),
             reaches_50_percent=2*len(wins)>=len(datasets), gained=sorted(wins-before),
             lost=sorted(before-wins), historical_first_or_tied=len(before)))
    print(f'{selected}: {len(wins)}/{len(datasets)} AUROC first or tied; target reached={2*len(wins)>=len(datasets)}')


if __name__ == '__main__':
    main()
