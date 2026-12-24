"""Core pure-PyTorch math for EpiC (Algorithm 1): guarded static target & unclipped forward KL."""

import math
from typing import Optional

import torch
import torch.nn.functional as F


def compute_epic_target_logits(
    pos_logits: torch.Tensor,
    neg_logits: torch.Tensor,
    alpha: float = 2.0,
    tau: float = 0.01,
    clip_m: float = 3.0,
    temperature: float = 1.0,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute log-probabilities of the guarded static EpiC target pi_alpha.

    Supports both 2D [N, V] and 3D [B, T, V] inputs. Processes rows in chunks in
    float32 to keep peak VRAM small over large vocabularies.

    At alpha == 0, recovers exact log pi_+ without requiring neg_logits.
    """
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha!r}")
    if not math.isfinite(tau) or not (0.0 < tau <= 1.0):
        raise ValueError(f"tau must be in (0, 1], got {tau!r}")
    if not math.isfinite(clip_m) or clip_m <= 0.0:
        raise ValueError(f"clip_m must be finite and > 0, got {clip_m!r}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    orig_shape = pos_logits.shape
    vocab_size = orig_shape[-1]
    pos_flat = pos_logits.detach().reshape(-1, vocab_size)
    neg_flat = neg_logits.detach().reshape(-1, vocab_size)

    log_tau = math.log(tau)
    out = torch.empty_like(pos_flat)
    n_rows = pos_flat.shape[0]

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        lp_pos = F.log_softmax(pos_flat[start:end].float() / temperature, dim=-1)
        if alpha == 0.0:
            out[start:end] = (lp_pos * temperature).to(out.dtype)
            continue
        lp_neg = F.log_softmax(neg_flat[start:end].float() / temperature, dim=-1)
        plaus_mask = lp_pos >= (lp_pos.amax(dim=-1, keepdim=True) + log_tau)
        s_tilde = (lp_pos - lp_neg).clamp(-clip_m, clip_m) * plaus_mask.float()
        log_target = F.log_softmax(lp_pos + alpha * s_tilde, dim=-1)
        out[start:end] = (log_target * temperature).to(out.dtype)

    return out.reshape(orig_shape)


def forward_kl_loss(
    student_logits: torch.Tensor,
    target_logits: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact, unclipped token-level forward KL: mean over valid tokens of KL(target || student)."""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    target_log_probs = F.log_softmax(target_logits.detach() / temperature, dim=-1)
    kl_per_token = F.kl_div(
        student_log_probs, target_log_probs, reduction="none", log_target=True
    ).sum(dim=-1)

    if labels is not None:
        valid = labels != -100
        if not valid.any():
            return kl_per_token.sum() * 0.0
        return kl_per_token[valid].mean()
    return kl_per_token.mean()
