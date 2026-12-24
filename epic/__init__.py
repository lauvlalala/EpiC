"""Epistemic Contrastive Self-Distillation (EpiC)."""

from epic.contexts import (
    DIRECT_PREFIX,
    REFLECTIVE_PREFIX,
    SETTINGS,
    ContextSpec,
    build_setting_prompts,
    get_setting,
)
from epic.data_collator import EpiCDataCollator
from epic.loss import compute_epic_target_logits, forward_kl_loss
from epic.metrics import PATTERNS, count_reflections

__all__ = [
    "ContextSpec",
    "DIRECT_PREFIX",
    "EpiCDataCollator",
    "PATTERNS",
    "REFLECTIVE_PREFIX",
    "SETTINGS",
    "build_setting_prompts",
    "compute_epic_target_logits",
    "count_reflections",
    "forward_kl_loss",
    "get_setting",
]
