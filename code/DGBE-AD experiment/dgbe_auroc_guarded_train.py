"""Replay a validation-selected epoch using the frozen Full training loop."""
import random

import numpy as np
import torch
from torch.nn import functional as F

from dgbe_ad.model import DGBEAD, MaskedAutoencoder, ResidualEncoder
from dgbe_ad.protocol import DeterministicEarlyStopper
from dgbe_ad.training import (SemiSupervisedTrainer, _binary_metrics, contamination_weights,
                              estimate_threshold, update_weighted_moments)


class AUROCTrainer(SemiSupervisedTrainer):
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
                if self.rank_weight and len(x_anomaly):
                    differences = e_u.reshape(-1, 1) - e_a.reshape(1, -1)
                    pair_loss = F.softplus(differences).mean(dim=1)
                    loss = loss + self.rank_weight * (pair_loss * w_u).sum() / (w_u.sum() + 1e-8)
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
                ae_scores = self.model.score_samples(x_anomaly, cat_anomaly).flatten()
                confident = energy.flatten()[final_weights.flatten() >= 0.5].sort().values
                saturated = ae_scores[ae_scores >= config.margin]
                record.update(radii=self.model.energy.radii.tolist(), mass=self.model.energy.mass.tolist(),
                              saturated_fraction=float(len(saturated)) / len(ae_scores),
                              confident_count=len(confident), saturated_inversion_fraction=None)
                if len(saturated) and len(confident):
                    above = len(confident) - torch.searchsorted(confident, saturated.contiguous(), right=True)
                    record["saturated_inversion_fraction"] = above.float().mean().item() / len(confident)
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
                    # Capture the epoch identified by validation while retaining original early stopping.
                    if epoch + 1 == self.target_epoch:
                        self.roc_epoch = epoch + 1
                        self.roc_snapshot = snapshot()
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


def fit(data, seed, device, protocol, config, target_epoch):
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
    trainer = AUROCTrainer(model, ae, config, seed=seed)
    trainer.rank_weight = 0.0
    trainer.target_epoch = target_epoch
    history = trainer.fit(unlabeled, anomalies, validation_num=validation, validation_labels=data['yv'])
    result = {}
    for policy in ("ap", "roc"):
        if policy == "roc" and not hasattr(trainer, "roc_snapshot"):
            raise ValueError("Planned epoch was not reached")
        epoch = trainer.best_epoch
        if policy == "roc":
            epoch = trainer.roc_epoch
            model.energy.load_state_dict(trainer.roc_snapshot["energy"])
            ae.load_state_dict(trainer.roc_snapshot["autoencoder"])
        model.encoder.eval()
        with torch.no_grad():
            scores = np.concatenate([model.score_samples(tensor(data["query"][i:i+2048])).cpu().numpy()
                                     for i in range(0, len(data["query"]), 2048)])
        result[policy] = (epoch, scores)
    fields = ("epoch", "validation_auroc", "validation_auprc", "radii", "mass", "saturated_fraction",
              "confident_count", "saturated_inversion_fraction")
    return result, [{k: r[k] for k in fields} for r in history]
