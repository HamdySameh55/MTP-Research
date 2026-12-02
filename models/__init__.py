"""Model and objective definitions for the AIE417 MTP Phase 1 project."""

from models.base_ntp import BaseNTP, CausalLMOutput
from models.mtp_model import GPT2MTP, ResidualHead
from models.objectives import (
    IGNORE_INDEX,
    build_mtp_targets,
    causal_lm_loss,
    mtp_loss,
    per_head_cross_entropy,
)

__all__ = [
    "BaseNTP",
    "CausalLMOutput",
    "GPT2MTP",
    "ResidualHead",
    "IGNORE_INDEX",
    "build_mtp_targets",
    "causal_lm_loss",
    "mtp_loss",
    "per_head_cross_entropy",
]
