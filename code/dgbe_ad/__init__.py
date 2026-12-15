"""DGBE-ADv0.13: DGBE-Lite with adaptive granular ball counts, validation early stopping, and scaled anomaly budget (50)."""

__version__ = "0.13.0"

from .model import DGBEAD, ResidualEncoder, MaskedAutoencoder, adaptive_ball_count
from .training import SemiSupervisedTrainer, TrainingConfig, contamination_weights, estimate_threshold
from .protocol import load_frozen_protocol, protocol_sha256

__all__ = ["DGBEAD", "ResidualEncoder", "MaskedAutoencoder", "SemiSupervisedTrainer",
           "TrainingConfig", "contamination_weights", "estimate_threshold", "adaptive_ball_count"]
__all__ += ["load_frozen_protocol", "protocol_sha256"]
