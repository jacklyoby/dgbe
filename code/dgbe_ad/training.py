"""End-to-end semi-supervised training and diagnostics for DGBE-AD."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F

from .model import DGBEAD, MaskedAutoencoder
from .protocol import DeterministicEarlyStopper


@dataclass
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 5e-4
    contamination: float = 0.10
    weight_temperature: float = 0.5
    assignment_temperature: float = 0.2
    ema_beta: float = 0.15
    margin: float = 4.0
    lambda_anomaly: float = 1.0
    lambda_reconstruction: float = 0.0
    mask_rate: float = 0.25
    anomaly_loss_type: str = "hinge"  # hinge, inverse, exponential
    r_min: float = 0.08
    pi_min: float = 0.01
    gradient_clip: float = 5.0
    warmup_epochs: int = 2
    weight_mode: str = "uniform"  # DGBE-Lite default; Full may use "contamination"
    threshold_mode: str = "quantile"  # quantile, trimmed_quantile, or mad
    threshold_trim_fraction: float = 0.01
    center_only: bool = False
    radius_shrinkage: float = 0.0  # 0=per-ball radii, 1=shared learned radius
    mass_smoothing: float = 0.0  # convex mixing with uniform mass
    early_stopping_patience: int = 5
    early_stopping_min_epochs: int = 5
    early_stopping_min_delta: float = 1e-4

    @classmethod
    def from_frozen_protocol(cls, protocol, **selected):
        """Construct the only TrainingConfig allowed for frozen runs."""
        joint = protocol["optimization"]["joint"]
        ball = protocol["ball_update"]
        stop = protocol["early_stopping"]
        fixed = protocol["hyperparameter_search"]["fixed_during_search"]
        values = {
            "epochs": joint["max_epochs"], "batch_size": joint["batch_size"],
            "learning_rate": joint["learning_rate"], "gradient_clip": joint["gradient_clip"],
            "warmup_epochs": joint["warmup_epochs"], "contamination": ball["contamination"],
            "weight_temperature": ball["weight_temperature"],
            "assignment_temperature": ball["assignment_temperature"], "ema_beta": ball["ema_beta"],
            "r_min": ball["r_min"], "pi_min": ball["pi_min"],
            "mass_smoothing": ball["mass_smoothing"],
            "lambda_reconstruction": protocol["loss"]["lambda_reconstruction_joint"],
            "threshold_trim_fraction": fixed["threshold_trim_fraction"],
            "early_stopping_patience": stop["patience"],
            "early_stopping_min_epochs": stop["minimum_epochs"],
            "early_stopping_min_delta": stop["min_delta"],
            **selected,
        }
        return cls(**values)


def _binary_metrics(labels, scores):
    """Average precision and tie-aware AUROC without sklearn."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    positives = labels == 1
    n_positive, n_negative = int(positives.sum()), int((~positives).sum())
    if not n_positive or not n_negative:
        raise ValueError("validation labels must contain both classes")
    descending = labels[np.argsort(-scores, kind="mergesort")]
    auprc = float((np.cumsum(descending) / np.arange(1, len(descending) + 1))[descending == 1].mean())
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    auroc = float((ranks[positives].sum() - n_positive * (n_positive + 1) / 2)
                  / (n_positive * n_negative))
    return auprc, auroc


def estimate_threshold(energy: torch.Tensor, contamination: float, threshold_mode: str = "quantile",
                       trim_fraction: float = 0.01):
    """Estimate a normal-support boundary without propagating gradients."""
    values = energy.detach().flatten()
    if not len(values):
        raise ValueError("energy must contain at least one value")
    quantile_level = min(max(1.0 - contamination, 0.0), 1.0)
    if threshold_mode == "quantile":
        return torch.quantile(values, quantile_level)
    if threshold_mode == "trimmed_quantile":
        trim = min(max(trim_fraction, 0.0), 0.49)
        keep = max(1, int(np.ceil((1.0 - trim) * len(values))))
        trimmed = values.sort().values[:keep]
        return torch.quantile(trimmed, quantile_level)
    if threshold_mode == "mad":
        median = values.median()
        mad = (values - median).abs().median()
        robust_sigma = 1.4826 * mad.clamp_min(torch.finfo(values.dtype).eps)
        probability = values.new_tensor(quantile_level).clamp(1e-5, 1 - 1e-5)
        normal_quantile = np.sqrt(2.0) * torch.erfinv(2 * probability - 1)
        return median + normal_quantile * robust_sigma
    raise ValueError(f"unknown threshold mode: {threshold_mode}")


def contamination_weights(energy: torch.Tensor, contamination: float, temperature: float,
                          mode: str = "contamination", threshold_mode: str = "quantile",
                          trim_fraction: float = 0.01):
    """Stopped-gradient normal-confidence weights and their robust quantile threshold."""
    with torch.no_grad():
        threshold = estimate_threshold(energy, contamination, threshold_mode, trim_fraction)
        if mode == "uniform":
            weights = torch.ones_like(energy)
        elif mode == "contamination":
            weights = torch.sigmoid((threshold - energy.detach()) / max(temperature, 1e-6))
        else:
            raise ValueError(f"unknown weight mode: {mode}")
    return weights, threshold


def _pairwise_overlap(centers: torch.Tensor, radii: torch.Tensor) -> float:
    if len(centers) < 2:
        return 0.0
    distance = torch.cdist(centers, centers)
    scale = radii[:, None] + radii[None, :]
    ratio = distance / (scale + 1e-8)
    ratio.fill_diagonal_(float("inf"))
    return float((ratio < 0.10).float().sum().item() / 2)


@torch.no_grad()
def update_weighted_moments(model: DGBEAD, z: torch.Tensor, weights: torch.Tensor,
                            config: TrainingConfig):
    """Weighted moments + EMA with radius/mass floors and dead-ball reinitialization."""
    local = model.energy.local_energy(z)
    assignment = torch.softmax(-local / config.assignment_temperature, dim=1)
    response = weights[:, None] * assignment
    nk = response.sum(dim=0) + model.eps
    center_hat = response.T @ z / nk[:, None]
    difference = z[:, None, :] - center_hat[None, :, :]
    radius2_hat = ((response * difference.square().sum(dim=2)).sum(dim=0)
                   / (z.shape[1] * nk) + config.r_min ** 2)
    mass_hat = nk / nk.sum()

    dead = mass_hat < config.pi_min
    reinitialized = int(dead.sum().item())
    if dead.any():
        # Re-seed dead balls with the most poorly covered samples.
        poorly_covered = model.energy(z).argsort(descending=True)
        for offset, ball in enumerate(torch.nonzero(dead, as_tuple=False).flatten()):
            sample = z[poorly_covered[offset % len(z)]]
            center_hat[ball] = sample
            radius2_hat[ball] = torch.clamp(model.energy.radii.median().square(), min=config.r_min ** 2)
            mass_hat[ball] = config.pi_min
        mass_hat /= mass_hat.sum()

    beta = config.ema_beta
    model.energy.centers.mul_(1 - beta).add_(beta * center_hat)
    if model.variant == "lite":
        model.energy.radii.fill_(1.0)
        model.energy.mass.fill_(1.0 / len(model.energy.mass))
        return {
            "reinitialized_balls": reinitialized,
            "min_radius": 1.0,
            "max_mass": 1.0 / len(model.energy.mass),
            "min_mass": 1.0 / len(model.energy.mass),
            "overlapping_pairs": _pairwise_overlap(model.energy.centers, model.energy.radii),
        }
    radius2 = (1 - beta) * model.energy.radii.square() + beta * radius2_hat
    shrinkage = min(max(config.radius_shrinkage, 0.0), 1.0)
    if shrinkage > 0:
        # Empirical-Bayes shrinkage: retain local scale while reducing the
        # variance of small/sparsely supported balls.
        global_radius2 = (mass_hat * radius2).sum() / mass_hat.sum().clamp_min(model.eps)
        radius2 = (1 - shrinkage) * radius2 + shrinkage * global_radius2
    model.energy.radii.copy_(torch.sqrt(radius2.clamp_min(config.r_min ** 2)))
    model.energy.mass.mul_(1 - beta).add_(beta * mass_hat)
    smoothing = min(max(config.mass_smoothing, 0.0), 1.0)
    if smoothing > 0:
        model.energy.mass.mul_(1 - smoothing).add_(smoothing / len(model.energy.mass))
    model.energy.mass.clamp_(min=config.pi_min)
    model.energy.mass.div_(model.energy.mass.sum())
    if config.center_only:
        model.energy.radii.fill_(1.0)
        model.energy.mass.fill_(1.0 / len(model.energy.mass))

    return {
        "reinitialized_balls": reinitialized,
        "min_radius": model.energy.radii.min().item(),
        "max_mass": model.energy.mass.max().item(),
        "min_mass": model.energy.mass.min().item(),
        "overlapping_pairs": _pairwise_overlap(model.energy.centers, model.energy.radii),
    }


class SemiSupervisedTrainer:
    """Alternates ball moment updates with encoder gradient updates."""

    def __init__(self, model: DGBEAD, autoencoder: MaskedAutoencoder,
                 config: Optional[TrainingConfig] = None, seed: int = 42):
        if autoencoder.encoder is not model.encoder:
            raise ValueError("model and autoencoder must share the same encoder")
        self.model = model
        self.autoencoder = autoencoder
        self.config = config or TrainingConfig()
        if model.variant == "lite":
            if self.config.weight_mode != "uniform":
                raise ValueError("DGBE-Lite requires weight_mode='uniform'")
            if self.config.lambda_reconstruction != 0:
                raise ValueError("DGBE-Lite requires lambda_reconstruction=0 during joint training")
            if model.hard_min:
                raise ValueError("DGBE-Lite requires soft-min (hard_min=False)")
        self.seed = seed

    def fit(self, x_unlabeled, x_anomaly, cat_unlabeled=None, cat_anomaly=None,
            unlabeled_truth=None, verbose=False, validation_num=None,
            validation_labels=None, validation_cat=None):
        config = self.config
        torch.manual_seed(self.seed)
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=config.learning_rate)
        history = []
        n = len(x_unlabeled)
        stopper = None
        if config.early_stopping_patience > 0 and validation_num is not None and validation_labels is not None:
            stopper = DeterministicEarlyStopper(
                config.early_stopping_min_epochs, config.early_stopping_patience,
                config.early_stopping_min_delta,
            )

        def snapshot():
            return {
                "autoencoder": {key: value.detach().cpu().clone()
                                for key, value in self.autoencoder.state_dict().items()},
                "energy": {key: value.detach().cpu().clone()
                           for key, value in self.model.energy.state_dict().items()},
            }

        for epoch in range(config.epochs):
            self.model.encoder.eval()
            with torch.no_grad():
                latent = self.model.encoder(x_unlabeled, cat_unlabeled)
                energy = self.model.energy(latent)
                mode = "uniform" if epoch < config.warmup_epochs else config.weight_mode
                weights, threshold = contamination_weights(
                    energy, config.contamination, config.weight_temperature, mode,
                    config.threshold_mode, config.threshold_trim_fraction,
                )
                moment_info = update_weighted_moments(self.model, latent, weights, config)

            order = torch.randperm(n, device=x_unlabeled.device)
            epoch_losses = []
            gradient_finite = True
            self.autoencoder.train()
            for start in range(0, n, config.batch_size):
                indices = order[start:start + config.batch_size]
                optimizer.zero_grad(set_to_none=True)
                z_u = self.model.encoder(x_unlabeled[indices], None if cat_unlabeled is None else cat_unlabeled[indices])
                e_u = self.model.energy(z_u)
                w_u = weights[indices]
                loss_u = (w_u * e_u).sum() / (w_u.sum() + 1e-8)

                if len(x_anomaly) and config.lambda_anomaly > 0:
                    z_a = self.model.encoder(x_anomaly, cat_anomaly)
                    e_a = self.model.energy(z_a)
                    loss_type = getattr(config, "anomaly_loss_type", "hinge")
                    if loss_type == "inverse":
                        loss_a = (1.0 / (e_a.clamp_min(1e-4) + 0.1)).mean()
                    elif loss_type == "exponential":
                        loss_a = torch.exp(-e_a / max(config.margin, 1e-4)).mean()
                    else:
                        loss_a = F.relu(config.margin - e_a).mean()
                else:
                    loss_a = loss_u.new_zeros(())
                if config.lambda_reconstruction > 0:
                    loss_r = self.autoencoder.masked_loss(
                        x_unlabeled[indices], None if cat_unlabeled is None else cat_unlabeled[indices],
                        config.mask_rate,
                    )
                else:
                    loss_r = loss_u.new_zeros(())
                loss = loss_u + config.lambda_anomaly * loss_a + config.lambda_reconstruction * loss_r
                loss.backward()
                for parameter in self.autoencoder.parameters():
                    if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                        gradient_finite = False
                torch.nn.utils.clip_grad_norm_(self.autoencoder.parameters(), config.gradient_clip)
                optimizer.step()
                epoch_losses.append((loss.detach(), loss_u.detach(), loss_a.detach(), loss_r.detach()))

            with torch.no_grad():
                self.model.encoder.eval()
                latent = self.model.encoder(x_unlabeled, cat_unlabeled)
                energy = self.model.energy(latent)
                final_weights, final_threshold = contamination_weights(
                    energy, config.contamination, config.weight_temperature, config.weight_mode,
                    config.threshold_mode, config.threshold_trim_fraction,
                )
                sorted_energy = energy.sort().values
                trimmed_energy = sorted_energy[:max(1, int(0.99 * len(sorted_energy)))]
                trimmed_threshold = estimate_threshold(
                    trimmed_energy, config.contamination, config.threshold_mode,
                    config.threshold_trim_fraction,
                )
                anomaly_energy = (self.model.score_samples(x_anomaly, cat_anomaly).mean().item()
                                  if len(x_anomaly) else float("nan"))
                stacked = torch.stack([torch.stack(items) for items in epoch_losses])
                record = {
                    "epoch": epoch + 1,
                    "loss": stacked[:, 0].mean().item(),
                    "loss_unlabeled": stacked[:, 1].mean().item(),
                    "loss_anomaly": stacked[:, 2].mean().item(),
                    "loss_reconstruction": stacked[:, 3].mean().item(),
                    "mean_unlabeled_energy": energy.mean().item(),
                    "mean_labeled_anomaly_energy": anomaly_energy,
                    "mean_weight": final_weights.mean().item(),
                    "min_weight": final_weights.min().item(),
                    "max_weight": final_weights.max().item(),
                    "weight_near_zero_fraction": (final_weights < 0.05).float().mean().item(),
                    "weight_near_one_fraction": (final_weights > 0.95).float().mean().item(),
                    "weight_threshold": final_threshold.item(),
                    "threshold_top1pct_sensitivity": abs(final_threshold.item() - trimmed_threshold.item()),
                    "finite_energy": bool(torch.isfinite(energy).all()),
                    "finite_gradient": gradient_finite,
                    **moment_info,
                }
                if unlabeled_truth is not None:
                    truth = torch.as_tensor(unlabeled_truth, device=final_weights.device).bool()
                    record["mean_normal_weight"] = final_weights[~truth].mean().item()
                    record["mean_unlabeled_anomaly_weight"] = final_weights[truth].mean().item() if truth.any() else float("nan")
                    record["mean_normal_energy"] = energy[~truth].mean().item()
                    record["mean_unlabeled_anomaly_energy"] = energy[truth].mean().item() if truth.any() else float("nan")
                if stopper is not None:
                    validation_score = self.model.score_samples(validation_num, validation_cat).cpu().numpy()
                    validation_auprc, validation_auroc = _binary_metrics(validation_labels, validation_score)
                    decision = stopper.update(epoch + 1, validation_auprc, validation_auroc, snapshot)
                    record["validation_auprc"] = validation_auprc
                    record["validation_auroc"] = validation_auroc
                    record["early_stopping_best_epoch"] = decision.best_epoch
                    record["early_stopping_improved"] = decision.improved
                history.append(record)
            if verbose and (epoch == 0 or (epoch + 1) % 10 == 0):
                print(f"joint epoch {epoch+1:03d} | loss {record['loss']:.4f} | "
                      f"E(A) {record['mean_labeled_anomaly_energy']:.3f} | w {record['mean_weight']:.3f}")
            if stopper is not None and decision.should_stop:
                break
        self.stopped_epoch = len(history)
        self.best_epoch = stopper.best_epoch if stopper is not None else len(history)
        if stopper is not None and stopper.best_snapshot is not None:
            self.autoencoder.load_state_dict(stopper.best_snapshot["autoencoder"])
            self.model.energy.load_state_dict(stopper.best_snapshot["energy"])
        return history

    def config_dict(self):
        return asdict(self.config)
