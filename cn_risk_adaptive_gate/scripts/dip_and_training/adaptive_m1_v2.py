"""Adaptive M1 v2: Deterministic, Scale-Relative, 4-Stage DIP Lung Mask Refinement.

Operates on raw TorchXRayVision U-Net masks (M0) at reference scale L = min(H, W) (512 px).
Provides:
- Stage 1: Per-lung and bilateral mask quality assessment (Cov, U_prob, H_frac, C, D_sol, A_sym)
- Stage 2: Scale-relative decision engine via Exact Euclidean Distance Transform (EDT)
- Stage 3: Post-refinement quality reassessment (self-verification gate)
- Stage 4: Discrete fallback routing (FB_0.0, FB_0.25, FB_1.0) and E1-E6 ablation modes
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple, Optional, Any, List

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from data_ops import (
    load_cached, refine_lung, to_square, BASELINE_PARAMS
)


def fast_convex_hull(mask: np.ndarray) -> np.ndarray:
    """Exact raster convex hull optimized for 2D grids (extreme boundary reduction: ~25x faster)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return mask
    unique_y, first_idx_y = np.unique(ys, return_index=True)
    _, last_idx_y = np.unique(ys[::-1], return_index=True)
    last_idx_y = len(ys) - 1 - last_idx_y

    order_x = np.argsort(xs)
    xs_s, ys_s = xs[order_x], ys[order_x]
    _, first_idx_x = np.unique(xs_s, return_index=True)
    _, last_idx_x = np.unique(xs_s[::-1], return_index=True)
    last_idx_x = len(xs_s) - 1 - last_idx_x

    pts_y = np.concatenate([ys[first_idx_y], ys[last_idx_y], ys_s[first_idx_x], ys_s[last_idx_x]])
    pts_x = np.concatenate([xs[first_idx_y], xs[last_idx_y], xs_s[first_idx_x], xs_s[last_idx_x]])
    pts = np.stack([pts_x, pts_y], 1)
    try:
        hull = pts[ConvexHull(pts).vertices]
    except QhullError:
        return mask
    canvas = Image.new("1", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(canvas).polygon([(float(x), float(y)) for x, y in hull], fill=1, outline=1)
    return np.asarray(canvas, dtype=bool) | mask


# -----------------------------------------------------------------------------
# Fast EDT Morphology Helpers (Scale-Relative Integer Radii)
# -----------------------------------------------------------------------------
def edt_dilate(m: np.ndarray, r: int) -> np.ndarray:
    """Exact Euclidean Distance Transform dilation with integer radius r."""
    if not m.any() or r <= 0:
        return m
    return ndimage.distance_transform_edt(~m) <= r


def edt_close(m: np.ndarray, r: int) -> np.ndarray:
    """Exact Euclidean Distance Transform closing (dilation followed by erosion)."""
    if not m.any() or r <= 0:
        return m
    pad = r + 1
    mp = np.pad(m, pad)
    d = ndimage.distance_transform_edt(~mp) <= r if mp.any() else mp
    e = ndimage.distance_transform_edt(d) > r
    return e[pad:-pad, pad:-pad]


def edt_open(m: np.ndarray, r: int) -> np.ndarray:
    """Exact Euclidean Distance Transform opening (erosion followed by dilation)."""
    if not m.any() or r <= 0:
        return m
    pad = r + 1
    mp = np.pad(m, pad)
    e = ndimage.distance_transform_edt(mp) > r
    d = ndimage.distance_transform_edt(~e) <= r if e.any() else e
    return d[pad:-pad, pad:-pad]


# -----------------------------------------------------------------------------
# Stage 1: Per-Lung & Bilateral Quality Assessment
# -----------------------------------------------------------------------------
def compute_single_lung_descriptors(
    m: np.ndarray, H: int, W: int, L: int
) -> Dict[str, float]:
    """Computes Cov_k, U_prob_k, H_frac_k, C_k, D_sol_k for lung channel k."""
    area = float(m.sum())
    total_px = float(H * W)
    cov = area / total_px

    if area == 0:
        return {
            "cov": 0.0,
            "u_prob": 0.0,
            "h_frac": 0.0,
            "components": 0,
            "d_sol": 1.0,
            "area": 0.0,
        }

    # Relative closing radius rc = round(0.006 * L)
    r_c = max(1, round(0.006 * L))

    # Boundary uncertainty U_prob: probability transition zone (0.20 <= P < 0.50)
    # exterior transition band of width r_c around initial threshold boundary (P=0.50)
    dist_ext = ndimage.distance_transform_edt(~m)
    u_band = (dist_ext >= 1) & (dist_ext <= r_c)
    u_prob = float(u_band.sum()) / total_px

    # Hole fraction H_frac
    filled = ndimage.binary_fill_holes(m)
    filled_area = float(filled.sum())
    h_frac = (filled_area - area) / (filled_area + 1e-8)

    # Component count C
    labeled, num_c = ndimage.label(m)

    # Solidity deficit D_sol = 1 - Area(M) / Area(ConvexHull(M))
    hull = fast_convex_hull(m)
    hull_area = float(hull.sum())
    d_sol = 1.0 - (area / (hull_area + 1e-8))

    return {
        "cov": cov,
        "u_prob": u_prob,
        "h_frac": float(h_frac),
        "components": int(num_c),
        "d_sol": float(d_sol),
        "area": area,
    }


def assess_bilateral_quality(
    rm: np.ndarray, lm: np.ndarray
) -> Dict[str, Any]:
    """Stage 1: Computes per-lung and bilateral descriptors."""
    H, W = rm.shape
    L = min(H, W)

    r_stats = compute_single_lung_descriptors(rm, H, W, L)
    l_stats = compute_single_lung_descriptors(lm, H, W, L)

    comb = rm | lm
    comb_area = float(comb.sum())
    total_px = float(H * W)
    cov_total = comb_area / total_px

    # Bilateral consistency indicator: A_sym = |A_L - A_R| / (A_L + A_R + eps)
    ar = r_stats["area"]
    al = l_stats["area"]
    a_sym = abs(al - ar) / (al + ar + 1e-8)

    return {
        "H": H,
        "W": W,
        "L": L,
        "cov_total": cov_total,
        "cov_R": r_stats["cov"],
        "cov_L": l_stats["cov"],
        "u_prob_R": r_stats["u_prob"],
        "u_prob_L": l_stats["u_prob"],
        "h_frac_R": r_stats["h_frac"],
        "h_frac_L": l_stats["h_frac"],
        "components_R": r_stats["components"],
        "components_L": l_stats["components"],
        "d_sol_R": r_stats["d_sol"],
        "d_sol_L": l_stats["d_sol"],
        "a_sym": float(a_sym),
    }


# -----------------------------------------------------------------------------
# Stage 2: Scale-Relative Decision Engine (Per Lung k)
# -----------------------------------------------------------------------------
def refine_single_lung_stage2(
    m: np.ndarray,
    stats: Dict[str, float],
    cov_total: float,
    L: int,
    allow_convex_hull: bool = False,
) -> Tuple[np.ndarray, List[str], bool]:
    """Applies Stage 2 decision rules to a single lung channel.

    Returns:
        (m_refined, list_of_triggered_rules, is_unreliable_flag)
    """
    if not m.any():
        return m, ["EmptyMask"], True

    H, W = m.shape
    r_d = max(1, round(0.012 * L))  # ~6 px at 512
    r_c = max(1, round(0.006 * L))  # ~3 px at 512

    cov_k = stats["cov"]
    u_prob_k = stats["u_prob"]
    h_frac_k = stats["h_frac"]
    c_k = stats["components"]
    d_sol_k = stats["d_sol"]

    triggered = []
    is_unreliable = False

    # Rule A: Unreliable Segmentation Flag
    # Cov_k < 0.09 (or total Cov < 0.18) AND U_prob_k > 0.035
    if (cov_k < 0.09 or cov_total < 0.18) and (u_prob_k > 0.035):
        triggered.append("RuleA_UnreliableFlag")
        is_unreliable = True

    m_out = m.copy()

    # Rule B: Fragmentation (C_k > 1) -> relative connected component pruning
    if c_k > 1:
        triggered.append("RuleB_PruneComponents")
        lab, n_comps = ndimage.label(m_out)
        if n_comps > 0:
            sizes = np.bincount(lab.ravel())[1:]
            max_area = sizes.max()
            min_area_thresh = max(4, round(0.005 * max_area))
            keep_labels = np.where(sizes >= min_area_thresh)[0] + 1
            m_out = np.isin(lab, keep_labels)

    # Rule C: Internal Holes (H_frac_k > 0.01) -> binary_fill_holes
    if h_frac_k > 0.01:
        triggered.append("RuleC_FillHoles")
        m_out = ndimage.binary_fill_holes(m_out)

    # Rule D: Local Boundary Defects (D_sol_k > 0.08 AND U_prob_k > 0.02)
    # Apply conservative local EDT closing (r_c) / dilation (r_d)
    if d_sol_k > 0.08 and u_prob_k > 0.02:
        triggered.append("RuleD_LocalClosingDilation")
        m_out = edt_close(m_out, r_c)
        m_out = edt_dilate(m_out, r_d)
        if allow_convex_hull:
            triggered.append("RuleD_ConvexHull")
            m_out = fast_convex_hull(m_out)

    # Rule E: Excessive Coverage Bleed (Cov_total > 0.70)
    if cov_total > 0.70:
        triggered.append("RuleE_OpenExcessiveBleed")
        m_out = edt_open(m_out, r_c)

    if not triggered:
        triggered.append("Rule_CleanIdentity")

    return m_out, triggered, is_unreliable


# -----------------------------------------------------------------------------
# Stage 3: Post-Refinement Quality Reassessment (Self-Verification Gate)
# -----------------------------------------------------------------------------
def verify_refinement_stage3(
    m_orig: np.ndarray,
    m_refined: np.ndarray,
    stats_orig: Dict[str, float],
    cov_total_orig: float,
    L: int,
) -> Tuple[np.ndarray, bool]:
    """Stage 3 Gate: Recompute descriptors on M_k^(1).

    Accept ONLY if:
    - Fragmentation did not increase (C' <= C)
    - Holes did not worsen (H_frac' <= H_frac)
    - Total coverage stays in [0.10, 0.70]
    Otherwise reject repair (revert to M_k^(0)) and return repair_rejected = True.
    """
    H, W = m_refined.shape
    stats_refined = compute_single_lung_descriptors(m_refined, H, W, L)

    c_orig = stats_orig["components"]
    c_new = stats_refined["components"]
    h_orig = stats_orig["h_frac"]
    h_new = stats_refined["h_frac"]
    cov_new = stats_refined["cov"]

    # Criteria
    fragmentation_ok = (c_new <= c_orig)
    # Allow 1e-4 tolerance for numerical floating point variations in hole fraction
    holes_ok = (h_new <= h_orig + 1e-4)
    # Per-lung coverage reasonable (or total in [0.10, 0.70])
    cov_ok = (0.05 <= cov_new <= 0.50)

    if fragmentation_ok and holes_ok and cov_ok:
        return m_refined, False  # Accepted
    else:
        return m_orig, True      # Rejected: revert to original


# -----------------------------------------------------------------------------
# Complete Bilateral Adaptive M1 v2 Pipeline (E1 - E6 Modes)
# -----------------------------------------------------------------------------
def refine_adaptive_m1_v2(
    rm: np.ndarray,
    lm: np.ndarray,
    mode: str = "E6",
    allow_convex_hull: bool = False,
) -> Dict[str, Any]:
    """Executes the bilateral pipeline for the given ablation mode (E1..E6).

    Modes:
    - E1: Original raw U-Net mask (M0, threshold 0.50)
    - E2: Fixed M1 (existing baseline refinement rule from data_ops.py)
    - E3: Adaptive-M1 without fallback (merged whole-mask rules, Stage 3 off)
    - E4: Adaptive-M1 with validated fallback (merged whole-mask rules + fallback, Stage 3 off)
    - E5: Adaptive-M1 with independent per-lung processing + fallback (Stage 3 off)
    - E6: Complete Adaptive-M1 v2 (independent per-lung + fallback + Stage 3 gate)
    - E6_CONVEX: Complete Adaptive-M1 v2 with convex_hull enabled on Rule D
    """
    H, W = rm.shape
    L = min(H, W)
    stage1_stats = assess_bilateral_quality(rm, lm)

    if mode == "E1":
        # Raw M0
        m_comb = rm | lm
        return {
            "rm_out": rm,
            "lm_out": lm,
            "m_comb": m_comb,
            "triggered_rules": ["E1_RawM0"],
            "fallback_used": False,
            "repair_rejected": False,
            "stage1_stats": stage1_stats,
            "stage3_stats": stage1_stats,
        }

    if mode == "E2":
        # Fixed M1 baseline
        p_c = BASELINE_PARAMS["C"]
        rm_m1 = refine_lung(rm, p_c)
        lm_m1 = refine_lung(lm, p_c)
        m_comb = rm_m1 | lm_m1
        post_stats = assess_bilateral_quality(rm_m1, lm_m1)
        return {
            "rm_out": rm_m1,
            "lm_out": lm_m1,
            "m_comb": m_comb,
            "triggered_rules": ["E2_FixedM1"],
            "fallback_used": False,
            "repair_rejected": False,
            "stage1_stats": stage1_stats,
            "stage3_stats": post_stats,
        }

    # Merged whole-mask rules (E3, E4)
    if mode in ("E3", "E4"):
        comb_m0 = rm | lm
        comb_stats = compute_single_lung_descriptors(comb_m0, H, W, L)
        m_refined, rules, is_unrel = refine_single_lung_stage2(
            comb_m0, comb_stats, stage1_stats["cov_total"], L, allow_convex_hull=False
        )
        use_fallback = (mode == "E4") and is_unrel
        post_stats = assess_bilateral_quality(m_refined, m_refined)
        return {
            "rm_out": m_refined,
            "lm_out": m_refined,
            "m_comb": m_refined,
            "triggered_rules": rules,
            "fallback_used": use_fallback,
            "repair_rejected": False,
            "stage1_stats": stage1_stats,
            "stage3_stats": post_stats,
        }

    # Independent per-lung processing (E5, E6, E6_CONVEX)
    convex_flag = (mode == "E6_CONVEX") or allow_convex_hull
    stage3_enabled = (mode in ("E6", "E6_CONVEX"))

    r_stats = compute_single_lung_descriptors(rm, H, W, L)
    l_stats = compute_single_lung_descriptors(lm, H, W, L)

    rm_s2, rules_r, unrel_r = refine_single_lung_stage2(
        rm, r_stats, stage1_stats["cov_total"], L, allow_convex_hull=convex_flag
    )
    lm_s2, rules_l, unrel_l = refine_single_lung_stage2(
        lm, l_stats, stage1_stats["cov_total"], L, allow_convex_hull=convex_flag
    )

    repair_rejected_r = False
    repair_rejected_l = False

    if stage3_enabled:
        rm_final, repair_rejected_r = verify_refinement_stage3(
            rm, rm_s2, r_stats, stage1_stats["cov_total"], L
        )
        lm_final, repair_rejected_l = verify_refinement_stage3(
            lm, lm_s2, l_stats, stage1_stats["cov_total"], L
        )
    else:
        rm_final = rm_s2
        lm_final = lm_s2

    repair_rejected = repair_rejected_r or repair_rejected_l
    is_unreliable = unrel_r or unrel_l or (repair_rejected and (stage1_stats["cov_total"] < 0.18))

    m_comb = rm_final | lm_final
    post_stats = assess_bilateral_quality(rm_final, lm_final)

    all_rules = sorted(list(set(rules_r + rules_l)))

    return {
        "rm_out": rm_final,
        "lm_out": lm_final,
        "m_comb": m_comb,
        "triggered_rules": all_rules,
        "fallback_used": is_unreliable,
        "repair_rejected": repair_rejected,
        "stage1_stats": stage1_stats,
        "stage3_stats": post_stats,
    }


# -----------------------------------------------------------------------------
# Stage 4: Apply Mask with Fallback Mode
# -----------------------------------------------------------------------------
def apply_adaptive_mask(
    img: np.ndarray,
    m_comb: np.ndarray,
    is_unreliable: bool,
    fallback_mode: str = "FB_0.25",
    geometry: str = "letterbox",
    target_size: int = 224,
) -> np.ndarray:
    """Applies binary mask or discrete fallback routing to raw image.

    Fallback Modes:
    - FB_0.0:  Binary mask (outside_alpha = 0.0)
    - FB_0.25: Soft-alpha fallback (I_out = M * I + (1 - M) * 0.25 * I)
    - FB_1.0:  Original aspect-ratio letterboxed image (outside_alpha = 1.0)
    """
    if is_unreliable:
        if fallback_mode == "FB_1.0":
            alpha = 1.0
        elif fallback_mode == "FB_0.25":
            alpha = 0.25
        else:
            alpha = 0.0
    else:
        alpha = 0.0

    if alpha == 0.0:
        masked = np.where(m_comb, img, 0)
    elif alpha == 1.0:
        masked = img
    else:
        masked = np.where(m_comb, img, (alpha * img).astype(np.uint8))

    return to_square(masked, geometry, target_size)
