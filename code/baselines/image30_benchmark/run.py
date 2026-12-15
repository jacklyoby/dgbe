"""Data splits, metrics and numerical result records for the ADBench experiments."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_ADBENCH = Path(__file__).resolve().parents[3] / "data" / "adbench"
TRANS = {'GBMOD', 'GBRAD', 'GBDO', 'MGBOD', 'CAD', 'ECOD', 'REPEN'}

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()

def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)

def csv_write(path, rows, fields):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def load_data(task):
    p = Path(task['path'])
    if task['source'] == 'ADBench57':
        with np.load(p, allow_pickle=False) as z:
            x = np.asarray(z['X'], dtype=np.float32)
            y = np.asarray(z['y']).reshape(-1)
        if not set(np.unique(y)).issubset({0, 1}):
            raise ValueError('Expected ADBench 0/1 labels')
    else:
        meta = task['metadata']
        a = loadmat(p)[meta['array_key']] if p.suffix.lower() == '.mat' else np.loadtxt(p, delimiter=',')
        if a.shape != (meta['N'], meta['D'] + 1):
            raise ValueError('Downloaded data shape changed')
        values, counts = np.unique(a[:, -1], return_counts=True)
        matching = values[counts == meta['NOutlier']]
        if len(values) != 2 or len(matching) != 1:
            raise ValueError('Cannot unambiguously identify anomaly label')
        x = np.asarray(a[:, :-1], dtype=np.float32)
        y = (a[:, -1] == matching[0]).astype(np.int64)
    if x.ndim != 2 or len(x) != len(y) or x.shape[1] == 0:
        raise ValueError('Invalid feature matrix')
    y = y.astype(np.int64)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Both classes are required')
    return x, y

def split_indices(y, seed, max_samples=10000):
    """Stratified cap without replacement; disjoint original-row 60/20/20 split."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in (0, 1)]
    if min(map(len, groups)) < 3:
        raise ValueError('At least 3 original rows per class are required')
    if max_samples and len(y) > max_samples:
        n1 = min(len(groups[1]), max_samples - 3, max(3, round(max_samples * len(groups[1]) / len(y))))
        n0 = min(len(groups[0]), max_samples - n1)
        n1 = max_samples - n0
        groups = [rng.choice(g, n, replace=False) for g, n in zip(groups, (n0, n1))]
    parts = [[], [], []]
    for group in groups:
        ids = rng.permutation(group)
        nv = nt = max(1, int(.2 * len(ids)))
        for dest, rows in zip(parts, (ids[:len(ids)-nv-nt], ids[len(ids)-nv-nt:len(ids)-nt], ids[len(ids)-nt:])):
            dest.extend(rows)
    return tuple(rng.permutation(np.asarray(p, dtype=np.int64)) for p in parts)

def prepare(task, seed, max_samples, budget):
    x, y = load_data(task)
    tr, va, te = split_indices(y, seed, max_samples)
    # Missing-value imputation and scaling are fit on training rows only.
    x = np.where(np.isfinite(x), x, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(x[tr], axis=0)
    median = np.where(np.isfinite(median), median, 0.)
    arrays = [np.where(np.isfinite(x[idx]), x[idx], median) for idx in (tr, va, te)]
    low = arrays[0].min(axis=0)
    span = arrays[0].max(axis=0) - low
    span = np.where(span > 1e-12, span, 1.)
    arrays = [((a-low)/span).astype(np.float32) for a in arrays]
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError('Nonfinite preprocessed features')
    semi = np.zeros(len(tr), dtype=np.int64)
    anomalies = np.flatnonzero(y[tr] == 1)
    marked = np.random.default_rng(seed).choice(anomalies, min(budget, len(anomalies)), replace=False)
    semi[marked] = 1
    audit = dict(original_n=len(y), features=x.shape[1], n_train=len(tr), n_validation=len(va), n_test=len(te),
                 train_anomalies=int(y[tr].sum()), validation_anomalies=int(y[va].sum()), test_anomalies=int(y[te].sum()),
                 labeled_anomalies=int(semi.sum()), split_sha256=hashlib.sha256(np.concatenate((tr, [-1], va, [-1], te)).tobytes()).hexdigest(),
                 labeled_original_rows=tr[marked].tolist())
    return dict(xtr=arrays[0], semi_y=semi, xv=arrays[1], yv=y[va], query=arrays[2]), y[te], te, audit

def score_metrics(y, scores):
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if scores.shape != y.shape or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite and match test labels')
    return dict(auroc=float(roc_auc_score(y, scores)), auprc=float(average_precision_score(y, scores)))

def latest_rows(path, repair=False):
    result = {}
    if not path.exists():
        return result
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        tail = raw.rsplit(b'\n', 1)[-1]
        try:
            json.loads(tail)
            raw += b'\n'
        except (ValueError, UnicodeDecodeError):
            raw = raw[:-len(tail)]
        if repair:
            path.write_bytes(raw)
    for line in raw.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        key = (r['method'], r['task_id'], r['seed'])
        if key not in result or result[key]['status'] != 'OK':
            result[key] = r
    return result

def summarize(out, manifest, latest):
    groups = {}
    for t in manifest['tasks']:
        groups.setdefault((t['source'], t['dataset']), []).append(t['task_id'])
    rows = []
    for (source, dataset), ids in sorted(groups.items()):
        for method in manifest['methods']:
            per_seed = []
            for seed in manifest['seeds']:
                rr = [latest.get((method, task, seed)) for task in ids]
                if all(r and r['status'] == 'OK' for r in rr):
                    per_seed.append({metric: statistics.mean(r[metric] for r in rr) for metric in ('auroc', 'auprc')})
            complete = len(per_seed) == len(manifest['seeds'])
            row = dict(source=source, dataset=dataset, method=method, runs_complete=len(per_seed), runs_expected=len(manifest['seeds']),
                       subtasks=len(ids), status='COMPLETE' if complete else 'INCOMPLETE')
            for metric in ('auroc', 'auprc'):
                row['mean_' + metric] = statistics.mean(r[metric] for r in per_seed) if complete else ''
                row['std_' + metric] = statistics.stdev(r[metric] for r in per_seed) if complete and len(per_seed) > 1 else ''
            rows.append(row)
    csv_write(out/'by_dataset_mean_std.csv', rows, list(rows[0]))
    for metric in ('auroc', 'auprc'):
        matrix = []
        for source, dataset in sorted(groups):
            rr = [r for r in rows if r['source'] == source and r['dataset'] == dataset]
            matrix.append(dict(source=source, dataset=dataset, **{r['method']: r['mean_'+metric] for r in rr}))
        csv_write(out/(metric+'_matrix.csv'), matrix, ['source', 'dataset']+manifest['methods'])
    macro = []
    for source in ['ALL'] + sorted({k[0] for k in groups}):
        for method in manifest['methods']:
            rr = [r for r in rows if r['method'] == method and (source == 'ALL' or r['source'] == source)]
            done = [r for r in rr if r['status'] == 'COMPLETE']
            macro.append(dict(source=source, method=method, datasets_complete=len(done), datasets_expected=len(rr),
                              macro_auroc=statistics.mean(r['mean_auroc'] for r in rr) if len(done)==len(rr) else '',
                              macro_auprc=statistics.mean(r['mean_auprc'] for r in rr) if len(done)==len(rr) else ''))
    csv_write(out/'macro_summary.csv', macro, list(macro[0]))
    csv_write(out/'runs.csv', list(latest.values()), ['method','source','dataset','task_id','seed','status','auroc','auprc','elapsed_seconds','n_train','n_validation','n_test','labeled_anomalies','error'])
    expected = len(manifest['tasks'])*len(manifest['seeds'])*len(manifest['methods'])
    successful = sum(r['status']=='OK' for r in latest.values())
    status = dict(status='COMPLETE' if successful==expected else 'INCOMPLETE', successful=successful, expected=expected,
                  errors=sum(r['status']=='ERROR' for r in latest.values()), invalid=sum(r['status']=='INVALID' for r in latest.values()))
    save(out/'status.json', status)
    return successful == expected
