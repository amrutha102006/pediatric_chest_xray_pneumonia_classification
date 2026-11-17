"""The Bayesian-optimisation search space (shared by the notebook and the CLI scripts)."""

from __future__ import annotations

from .data_ops import BASELINE_PARAMS


def search_space(trial, exp: str) -> dict:
    p = {
        # ---- optimisation / regularisation
        "lr": trial.suggest_float("lr", 1e-5, 5e-4, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 5e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
        "class_weight_power": trial.suggest_float("class_weight_power", 0.0, 1.0),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "freeze": trial.suggest_categorical("freeze", ["none", "stem", "layer1", "layer2"]),
        "cosine": trial.suggest_categorical("cosine", [False, True]),
        # ---- augmentation aimed at the acquisition shift found in the audits
        "rotation_deg": trial.suggest_float("rotation_deg", 0.0, 10.0),
        "scale_min": trial.suggest_float("scale_min", 0.75, 1.0),
        "intensity_jitter": trial.suggest_float("intensity_jitter", 0.0, 0.3),
        "hflip": trial.suggest_categorical("hflip", [False, True]),
    }
    if exp == "B":
        p["geometry"] = trial.suggest_categorical("geometry", ["resize", "letterbox"])  # DIP preprocessing
    else:
        p["geometry"] = "letterbox"
        # ---- segmentation post-processing on the raw U-Net (M0) masks
        p["min_component_frac"] = trial.suggest_float("min_component_frac", 0.001, 0.05, log=True)
        p["close_radius"] = trial.suggest_int("close_radius", 0, 8)
        p["convex_hull"] = trial.suggest_categorical("convex_hull", [False, True])
        p["dilate_px"] = trial.suggest_int("dilate_px", 0, 16)               # at 512-px scale
        p["outside_alpha"] = trial.suggest_float("outside_alpha", 0.0, 0.5)  # 0 = hard mask
        p["outside_fill"] = trial.suggest_categorical("outside_fill", ["zero", "lung_mean"])
    return p


def baseline_trial_params(exp: str) -> dict:
    """The recorded configuration, expressed as Optuna trial parameters (enqueued as trial 0)."""
    b = dict(BASELINE_PARAMS[exp]); b.setdefault("cosine", False)
    if exp == "C":
        b.pop("geometry", None)
    return b
