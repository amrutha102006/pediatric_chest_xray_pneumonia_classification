"""Two-Stage Risk Assessment Engine (Stage 1 Context + Stage 2 Post-Verification Fusion).

Supports 4 evaluation modes:
- "baseline": Fixed verification (ignores risk score; binary dip_inbox vs quarantine).
- "additive": Candidate 1 linear weighted sum R = sum(w_i * r_i).
- "multiplicative": Candidate 2 product-saturation heuristic R = 1 - prod(1 - w_i * r_i).
  Note: Explicitly a heuristic escalation preference for compounding moderate risks,
  NOT a probabilistic Bayesian independence claim.
- "hybrid": Candidate 3 worst-case-sensitive fusion R = 0.6 * max_i(r_i) + 0.4 * sum(w_i * r_i).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

VALID_RISK_MODES = ("baseline", "additive", "multiplicative", "hybrid")
DEFAULT_WEIGHTS: Tuple[float, float, float, float] = (0.25, 0.20, 0.25, 0.30)
DEFAULT_THRESHOLDS: Tuple[float, float, float] = (0.25, 0.55, 0.85)


@dataclass(frozen=True)
class Stage1Context:
    """Preliminary pre-decryption context risk vector (never an authorization)."""

    r_dev: float
    r_net: float
    r_ses: float
    r_ctx: float


@dataclass(frozen=True)
class Stage2RiskResult:
    """Post-SecurityGate fused risk assessment and 4-tier policy classification."""

    mode: str
    r_dev: float
    r_net: float
    r_ses: float
    r_img: float
    r_ctx: float
    r_fused: float
    tier: str
    metadata_consistent: bool
    lsb_ones_ratio: float


def _clip01(val: float) -> float:
    return float(min(1.0, max(0.0, val)))


def compute_stage1_context_risk(
    device_record: Optional[Mapping[str, Any]],
    recent_failure_rate: float = 0.0,
    observed_rtt_ms: Optional[float] = None,
    baseline_rtt_ms: Optional[float] = None,
    clock_skew_sec: float = 0.0,
    burst_rate_per_min: float = 0.0,
) -> Stage1Context:
    """Compute preliminary Stage 1 context risk BEFORE decryption.

    Device status mapping:
    - ACTIVE -> 0.0
    - PROVISIONAL -> 0.4
    - REVOKED or unregistered -> 1.0

    Network RTT calibration:
    - Benign WAN RTTs (<= 120 ms and <= 4.0x baseline) yield r_net = 0.0 so normal
      clinical WAN links do not trigger false escalations. Extreme jitter/spikes
      above those bounds smoothly raise r_net toward 1.0.
    """
    if device_record is None:
        r_dev = 1.0
    else:
        status = str(device_record.get("status", "REVOKED")).upper()
        if status == "ACTIVE":
            r_dev = 0.0
        elif status == "PROVISIONAL":
            r_dev = 0.4
        else:
            r_dev = 1.0

    # Network anomaly scoring (calibrated to tolerate normal WAN RTT)
    r_net = 0.0
    if observed_rtt_ms is not None and observed_rtt_ms > 0:
        base = float(baseline_rtt_ms) if (baseline_rtt_ms is not None and baseline_rtt_ms > 0) else 20.0
        ratio = float(observed_rtt_ms) / max(base, 10.0)
        if observed_rtt_ms > 120.0 or ratio > 4.0:
            ratio_term = max(0.0, (ratio - 4.0) / 10.0)
            abs_term = max(0.0, (float(observed_rtt_ms) - 120.0) / 800.0)
            r_net = _clip01(ratio_term + abs_term)

    # Session risk: failure history + clock skew + burst rate
    fail_term = _clip01(float(recent_failure_rate))
    skew_abs = abs(float(clock_skew_sec))
    skew_term = _clip01(max(0.0, (skew_abs - 5.0) / 120.0))
    burst_term = _clip01(max(0.0, (float(burst_rate_per_min) - 30.0) / 60.0))
    r_ses = _clip01(max(fail_term, 0.6 * fail_term + 0.4 * skew_term, burst_term, skew_term))

    # Preliminary context summary (average of the 3 context dimensions)
    r_ctx = _clip01((r_dev + r_net + r_ses) / 3.0)
    return Stage1Context(r_dev=round(r_dev, 6), r_net=round(r_net, 6), r_ses=round(r_ses, 6), r_ctx=round(r_ctx, 6))


def _classify_tier(r_fused: float, thresholds: Tuple[float, float, float]) -> str:
    tau_1, tau_2, tau_3 = thresholds
    if r_fused < tau_1:
        return "LOW"
    if r_fused < tau_2:
        return "MEDIUM"
    if r_fused < tau_3:
        return "HIGH"
    return "CRITICAL"


def compute_stage2_fused_risk(
    stage1: Stage1Context,
    decoded_image_u8: np.ndarray,
    header_dict: Mapping[str, Any],
    mode: str = "hybrid",
    weights: Sequence[float] = DEFAULT_WEIGHTS,
    thresholds: Tuple[float, float, float] = DEFAULT_THRESHOLDS,
    failed_block_ratio: float = 0.0,
) -> Stage2RiskResult:
    """Compute Stage 2 post-verification image residual risk and fuse all 4 dimensions."""
    if mode not in VALID_RISK_MODES:
        raise ValueError(f"mode must be one of {VALID_RISK_MODES}, got {mode!r}.")
    if len(weights) != 4:
        raise ValueError("weights must have 4 elements: (w_dev, w_net, w_ses, w_img).")
    if len(thresholds) != 3 or not (thresholds[0] < thresholds[1] < thresholds[2]):
        raise ValueError("thresholds must be strictly increasing (tau_1, tau_2, tau_3).")

    h, w = decoded_image_u8.shape[:2]
    hdr_h = header_dict.get("height")
    hdr_w = header_dict.get("width")
    metadata_consistent = True
    if hdr_h is not None and hdr_w is not None:
        metadata_consistent = (int(hdr_h) == int(h)) and (int(hdr_w) == int(w))

    lsb_ones_ratio = float(np.mean(decoded_image_u8 & 0x01))
    # Natural/watermarked LSBs hover near 0.50; large deviation (>0.10) indicates statistical anomaly
    lsb_dev = abs(lsb_ones_ratio - 0.5) * 2.0
    lsb_residual = _clip01(max(0.0, (lsb_dev - 0.15) / 0.35))

    if not metadata_consistent:
        r_img = 1.0
    else:
        r_img = _clip01(max(float(failed_block_ratio), lsb_residual))

    r_vec = (stage1.r_dev, stage1.r_net, stage1.r_ses, r_img)
    w_vec = tuple(float(x) for x in weights)
    linear_sum = sum(wi * ri for wi, ri in zip(w_vec, r_vec))

    if mode == "baseline":
        r_fused = 0.0
        tier = "LOW"
    elif mode == "additive":
        r_fused = _clip01(linear_sum)
        tier = _classify_tier(r_fused, thresholds)
    elif mode == "multiplicative":
        # Heuristic saturation preference (not a Bayesian independence assumption)
        prod_term = 1.0
        for wi, ri in zip(w_vec, r_vec):
            prod_term *= (1.0 - _clip01(wi * ri))
        r_fused = _clip01(1.0 - prod_term)
        tier = _classify_tier(r_fused, thresholds)
    else:  # "hybrid"
        r_fused = _clip01(0.6 * max(r_vec) + 0.4 * linear_sum)
        tier = _classify_tier(r_fused, thresholds)

    return Stage2RiskResult(
        mode=mode,
        r_dev=stage1.r_dev,
        r_net=stage1.r_net,
        r_ses=stage1.r_ses,
        r_img=round(r_img, 6),
        r_ctx=stage1.r_ctx,
        r_fused=round(r_fused, 6),
        tier=tier,
        metadata_consistent=metadata_consistent,
        lsb_ones_ratio=round(lsb_ones_ratio, 6),
    )
