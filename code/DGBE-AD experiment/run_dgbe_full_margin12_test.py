"""Test the locked Full margin=12 configuration against the Image30 baselines."""
import argparse
from dataclasses import replace
import os
from types import SimpleNamespace

import run_dgbe_full_ablation_validation as ablation

full = ablation.full
image30 = full.image30
OUTPUT = full.HERE / 'Result/Image30_DGBE_Full_Margin12_Test_B30'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify splits and baselines without fitting')
    args = parser.parse_args()
    tasks, seeds, protocol, control, _, _ = ablation.load_inputs()
    config = replace(control, margin=12.0)
    device = ablation.DEVICE
    if not full.torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    full.torch.set_num_threads(2)
    if args.check:
        full.run(SimpleNamespace(device=device, check=True))
        print('CHECK PASSED: test scoring, 150 Full fits, margin=12, latent=8, n_balls=3, budget=30.')
        return

    reference = image30.read(full.IMAGE30 / 'manifest.json')
    methods = [method for method in reference['methods'] if method != 'DGBE-Lite']
    if len(methods) != 11:
        raise ValueError('Expected 11 Image30 baselines')
    baseline_path = full.IMAGE30 / 'runs.jsonl'
    baselines = image30.latest_rows(baseline_path)
    for task in tasks:
        task_id = task['task_id']
        for seed in seeds:
            anchor = baselines['DGBE-Lite', task_id, seed]
            for method in methods:
                row = baselines[method, task_id, seed]
                if row['status'] != 'OK' or row['requested_budget'] != 30:
                    raise ValueError(f'Invalid baseline {method}, {task_id}, seed {seed}')
                full.check_pair(anchor, row)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = OUTPUT / 'RUNNING.lock'
    with lock.open('x') as handle:
        handle.write(str(os.getpid()))
    original_output = full.OUTPUT
    try:
        full.OUTPUT = OUTPUT
        print('TEST: Full margin=12, latent=8, n_balls=3, budget=30, seeds=42–46.', flush=True)
        full.evaluate(tasks, seeds, methods, baselines, baseline_path, protocol, config, device)
        report = image30.read(OUTPUT / 'comparison.json')
        if not report['complete']:
            raise RuntimeError('Test comparison is incomplete')
        print(f"RESULT: {report['auroc_first_or_tied']}/{report['datasets_expected']} "
              f"({report['win_fraction_of_all']:.1%}) AUROC first or tied; "
              f"reaches 50%: {report['reaches_50_percent']}", flush=True)
    finally:
        full.OUTPUT = original_output
        lock.unlink()


if __name__ == '__main__':
    main()
