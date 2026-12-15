"""Discover the 57 ADBench dataset families and their subtasks."""
from pathlib import Path
import re
from typing import Dict, List

CV_FAMILIES = ("CIFAR10", "FashionMNIST", "MNIST-C", "MVTec-AD", "SVHN")
NLP_FAMILIES = ("agnews", "amazon", "imdb", "yelp", "20news")


def adbench_family_name(stem: str, domain: str) -> str:
    if domain == "Classical":
        return re.sub(r"^\d+_", "", stem)
    for family in CV_FAMILIES + NLP_FAMILIES:
        if stem == family or stem.startswith(family + "_"):
            return "20newsgroups" if family == "20news" else family
    raise ValueError(f"cannot map ADBench task to a logical dataset: {stem}")


def discover_adbench_tasks(root: Path) -> List[Dict]:
    folders = (
        ("Classical", "Classical"),
        ("CV", "CV_by_ResNet18"),
        ("NLP", "NLP_by_BERT"),
    )
    tasks = []
    for domain, folder in folders:
        d_path = root / folder
        if not d_path.is_dir():
            continue
        for path in sorted(d_path.glob("*.npz")):
            tasks.append({
                "task": path.stem,
                "family": adbench_family_name(path.stem, domain),
                "domain": domain,
                "path": path,
            })
    return tasks


def discover(args):
    tasks = []
    if args.sources in ('all', 'adbench'):
        found = discover_adbench_tasks(args.adbench_root)
        if len({t['family'] for t in found}) != 57:
            raise ValueError('ADBench must contain all 57 logical datasets (Classical, CV_by_ResNet18, NLP_by_BERT). Check --adbench-root.')
        for t in found:
            tasks.append(dict(task_id='ADBench57/' + t['task'], source='ADBench57',
                              dataset=t['family'], domain=t['domain'], path=str(t['path'].resolve())))
    if args.datasets:
        wanted = set(args.datasets.split(','))
        available = {t['dataset'] for t in tasks} | {t['task_id'] for t in tasks}
        if wanted - available:
            raise ValueError('Unknown datasets: ' + repr(wanted - available))
        tasks = [t for t in tasks if t['dataset'] in wanted or t['task_id'] in wanted]
    if not tasks or len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('Empty or duplicated task inventory')
    return tasks
