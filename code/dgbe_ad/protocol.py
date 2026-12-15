"""Frozen, deterministic experiment protocol utilities."""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np


PROTOCOL_PATH = Path(__file__).resolve().parents[1] / "protocol" / "frozen_protocol_v1.json"
EXPECTED_PROTOCOL_ID = "DGBE-AD-FROZEN-v1.0"
LOCKED_PROTOCOL_SHA256 = "d1fd1fc660e8854b97b2327322739ec6706fa624cfebaf91613c5fa852c430da"

CANDIDATE_VALIDATION_COLUMNS = (
    "protocol_id", "protocol_sha256", "run_id", "dataset", "method", "label_budget",
    "label_seed", "model_seed", "hyperparameter_id", "best_epoch", "stopped_epoch",
    "validation_auprc", "validation_auroc", "checkpoint_path", "finite",
)
SELECTED_TEST_COLUMNS = (
    "protocol_id", "protocol_sha256", "dataset", "method", "label_budget",
    "hyperparameter_id", "selected_run_id", "selected_label_seed", "selected_model_seed",
    "validation_auprc", "validation_auroc", "test_auprc", "test_auroc",
)


def load_frozen_protocol(path: Path | str = PROTOCOL_PATH) -> dict[str, Any]:
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_protocol(protocol)
    return protocol


def canonical_protocol_bytes(protocol: dict[str, Any]) -> bytes:
    return json.dumps(protocol, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def protocol_sha256(protocol: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_protocol_bytes(protocol)).hexdigest()


def validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("protocol_id") != EXPECTED_PROTOCOL_ID:
        raise ValueError("unexpected or missing frozen protocol_id")
    if protocol.get("status") != "frozen":
        raise ValueError("protocol status must be frozen")
    if protocol["data"]["split"] != [0.6, 0.2, 0.2]:
        raise ValueError("frozen split must be 60/20/20")
    if protocol["label_sampling"]["label_seeds"] != [2, 4, 8]:
        raise ValueError("frozen label seeds must be [2,4,8]")
    if protocol["label_sampling"]["model_seeds"] != [2, 4, 8]:
        raise ValueError("frozen model seeds must be [2,4,8]")
    search = protocol["hyperparameter_search"]
    count = (len(search["stage_1_structure"]["n_balls"])
             + len(search["stage_2_boundary"]["margin"])
             * len(search["stage_2_boundary"]["lambda_anomaly"])
             + len(search["stage_3_robustness"]["radius_shrinkage"])
             * len(search["stage_3_robustness"]["threshold_mode"]))
    if count != search["candidate_count"]:
        raise ValueError("candidate_count does not match the frozen staged grid")
    if protocol_sha256(protocol) != LOCKED_PROTOCOL_SHA256:
        raise ValueError("frozen protocol content differs from its locked SHA-256")


def stratified_split_indices(y, seed: int = 42, ratios=(0.6, 0.2, 0.2)):
    """One deterministic split. Indices are sorted to freeze row order."""
    y = np.asarray(y)
    if len(ratios) != 3 or not np.isclose(sum(ratios), 1.0):
        raise ValueError("ratios must contain train/validation/test and sum to one")
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        if len(indices) < 3:
            raise ValueError(f"class {label!r} has fewer than three samples")
        indices = rng.permutation(indices)
        n_train = int(np.floor(ratios[0] * len(indices)))
        n_validation = int(np.floor(ratios[1] * len(indices)))
        if min(n_train, n_validation, len(indices) - n_train - n_validation) < 1:
            raise ValueError(f"class {label!r} cannot satisfy non-empty stratified splits")
        boundaries = (indices[:n_train], indices[n_train:n_train + n_validation],
                      indices[n_train + n_validation:])
        for destination, values in zip(parts, boundaries):
            destination.extend(values.tolist())
    return tuple(np.sort(np.asarray(values, dtype=np.int64)) for values in parts)


def nested_anomaly_labels(train_indices, y, label_seed: int,
                          budgets=(5, 10, 20, 30), minimum_unlabeled=1):
    """Return nested labeled anomaly indices; infeasible budgets map to None."""
    train_indices = np.asarray(train_indices, dtype=np.int64)
    y = np.asarray(y)
    anomaly_indices = train_indices[y[train_indices] == 1]
    permutation = np.random.default_rng(label_seed).permutation(anomaly_indices)
    result = {}
    for budget in budgets:
        feasible = budget > 0 and len(permutation) - budget >= minimum_unlabeled
        result[int(budget)] = np.sort(permutation[:budget]).astype(np.int64) if feasible else None
    return result


def validate_result_row(row: dict[str, Any], schema: str) -> None:
    columns = CANDIDATE_VALIDATION_COLUMNS if schema == "candidate_validation" else (
        SELECTED_TEST_COLUMNS if schema == "selected_test" else None
    )
    if columns is None:
        raise ValueError(f"unknown result schema: {schema}")
    missing = set(columns) - set(row)
    extra = set(row) - set(columns)
    if missing or extra:
        raise ValueError(f"result schema mismatch; missing={sorted(missing)}, extra={sorted(extra)}")


@dataclass
class EarlyStoppingDecision:
    improved: bool
    should_stop: bool
    best_epoch: int


class DeterministicEarlyStopper:
    """AUPRC-first early stopping with AUROC and earlier-epoch tie breaks."""

    def __init__(self, minimum_epochs=20, patience=15, min_delta=1e-4):
        self.minimum_epochs = int(minimum_epochs)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_auprc = -float("inf")
        self.best_auroc = -float("inf")
        self.best_epoch = 0
        self.best_snapshot = None

    def update(self, epoch: int, auprc: float, auroc: float,
               snapshot_factory: Callable[[], Any] | None = None) -> EarlyStoppingDecision:
        primary = auprc > self.best_auprc + self.min_delta
        secondary = abs(auprc - self.best_auprc) <= self.min_delta and auroc > self.best_auroc
        improved = primary or secondary
        if improved:
            self.best_auprc, self.best_auroc, self.best_epoch = float(auprc), float(auroc), int(epoch)
            self.best_snapshot = copy.deepcopy(snapshot_factory()) if snapshot_factory else None
        should_stop = epoch >= self.minimum_epochs and epoch - self.best_epoch >= self.patience
        return EarlyStoppingDecision(improved, should_stop, self.best_epoch)
