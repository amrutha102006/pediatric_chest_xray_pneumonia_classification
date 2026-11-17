"""Fast GPU engine for the Bayesian optimisation (used by the Colab notebook).

Why it is fast
--------------
The original loop decoded every JPEG, resized it and normalised it on the CPU
every epoch (~135 s/epoch). Here, for each trial:

1. Pre-processing (mask post-processing for Exp C + geometry to 224x224) is run
   ONCE per trial, in parallel on all CPU cores, from the 512-px cache.
2. All images (train + val, ~4,600 x 224 x 224 uint8 = ~230 MB) are put on the
   GPU as one tensor.
3. Augmentation (rotation, zoom-crop, brightness/contrast, flip) runs on the GPU
   per batch with affine_grid / grid_sample.
4. Mixed precision (fp16 autocast) + channels_last + cudnn.benchmark.

So an epoch is pure GPU compute. The TEST split is only turned into a tensor
inside final_run(), never during the search.
"""

from __future__ import annotations

import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import build_model, save_json, seed_everything
from .data_ops import (BASELINE_PARAMS, IMAGENET_MEAN, IMAGENET_STD, apply_mask, column, labels, load_cached,
                       lung_mask, prep_one, select, to_square, write_csv)
from .metrics import calibrate_threshold, metrics_at

SEG_KEYS = ("min_component_frac", "close_radius", "convex_hull", "dilate_px", "outside_alpha", "outside_fill")


# ------------------------------------------------------------ pre-processing
def preprocess(keys: list[str], cache_dir: Path, exp: str, p: dict, workers: int | None = None) -> torch.Tensor:
    """Return uint8 tensor [N,1,224,224].

    Worker processes run `data_ops.prep_one`, which imports only numpy/PIL/scipy
    (NOT torch), so each process costs ~100 MB instead of ~1-2 GB. If the process
    pool still fails (low RAM, Windows spawn quirks) it falls back to threads.
    """
    seg = {k: p[k] for k in SEG_KEYS} if exp == "C" else None
    fn = partial(prep_one, cache_dir=str(cache_dir), exp=exp, geometry=p["geometry"], seg=seg)
    workers = max(1, min(workers or 4, 4, os.cpu_count() or 1))
    arrs = None
    if workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                arrs = list(ex.map(fn, keys, chunksize=64))
        except Exception as e:  # noqa: BLE001  (BrokenProcessPool, MemoryError, ...)
            print(f"  process pool failed ({type(e).__name__}); falling back to threads", flush=True)
    if arrs is None:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            arrs = list(ex.map(fn, keys))
    return torch.from_numpy(np.stack(arrs))[:, None]


class TensorCache:
    """Memoises pre-processed tensors (Exp B only has two geometries, so it is reused)."""

    def __init__(self, cache_dir: Path, workers: int | None = None):
        self.cache_dir, self.workers, self.store = Path(cache_dir), workers, {}

    def get(self, keys, exp, p, tag):
        sig = (tag, exp, p["geometry"], tuple((k, p[k]) for k in SEG_KEYS) if exp == "C" else None)
        if sig not in self.store:
            t0 = time.time()
            self.store[sig] = preprocess(list(keys), self.cache_dir, exp, p, self.workers)
            print(f"  preprocessed {len(keys)} {tag} images in {time.time()-t0:.1f}s", flush=True)
            if exp == "C" and len(self.store) > 6:          # keep memory bounded
                self.store.pop(next(iter(self.store)))
        return self.store[sig]


# --------------------------------------------------------------- GPU aug
_MEAN = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)


def to_input(xb_uint8: torch.Tensor, p: dict | None, train: bool) -> torch.Tensor:
    x = xb_uint8.float().div_(255.0)                          # [B,1,H,W] on GPU
    b = x.shape[0]
    if train and p is not None:
        dev = x.device
        if p["rotation_deg"] > 0 or p["scale_min"] < 1.0:
            ang = (torch.rand(b, device=dev) * 2 - 1) * math.radians(p["rotation_deg"])
            s = p["scale_min"] + torch.rand(b, device=dev) * (1 - p["scale_min"])   # crop fraction
            tx = (torch.rand(b, device=dev) * 2 - 1) * (1 - s)
            ty = (torch.rand(b, device=dev) * 2 - 1) * (1 - s)
            theta = torch.stack([torch.stack([s * torch.cos(ang), -s * torch.sin(ang), tx], 1),
                                 torch.stack([s * torch.sin(ang), s * torch.cos(ang), ty], 1)], 1)
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        if p["intensity_jitter"] > 0:
            j = p["intensity_jitter"]
            c = 1 + (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * j
            br = (torch.rand(b, 1, 1, 1, device=dev) * 2 - 1) * j * 0.5
            m = x.mean(dim=(2, 3), keepdim=True)
            x = ((x - m) * c + m + br).clamp_(0, 1)
        if p.get("hflip"):
            flip = torch.rand(b, device=dev) < 0.5
            x = torch.where(flip.view(b, 1, 1, 1), x.flip(-1), x)
    x = x.expand(-1, 3, -1, -1)
    return ((x - _MEAN.to(x.device)) / _STD.to(x.device)).contiguous(memory_format=torch.channels_last)


# --------------------------------------------------------------- training
def _predict(model, X, device, bs=128):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(to_input(X[i:i + bs].to(device, non_blocking=True), None, False)).float(), 1)[:, 1])
    return torch.cat(out).cpu().numpy()


def train_fast(Xtr, ytr, Xva, yva, p, epochs, device, seed=42, pretrained=True, on_epoch=None, verbose=True):
    """Returns best_state (by val MCC), history list of dicts, val probs of best epoch."""
    seed_everything(seed)
    torch.backends.cudnn.benchmark = True
    Xtr, Xva = Xtr.to(device), Xva.to(device)
    ytr = np.array(ytr); yva = np.array(yva)
    ytr_t = torch.as_tensor(ytr, device=device)
    model = build_model(p, pretrained).to(device).to(memory_format=torch.channels_last)
    counts = np.bincount(ytr, minlength=2).astype(float)
    w = torch.tensor((len(ytr) / (2 * counts)) ** p["class_weight_power"], dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=p["label_smoothing"])
    eval_crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=p["lr"],
                            weight_decay=p["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if p.get("cosine") else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    n = len(Xtr); bs = min(p["batch_size"], n)
    hist, best = [], {"mcc": -2.0, "state": None, "probs": None, "epoch": 0}
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        perm = torch.randperm(n, device=device)
        for i in range(0, n - bs + 1, bs):                   # drop_last
            idx = perm[i:i + bs]
            xb = to_input(Xtr[idx], p, True); yb = ytr_t[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * bs
        if sched: sched.step()
        pv = _predict(model, Xva, device)
        with torch.no_grad():
            vl = eval_crit(torch.log(torch.tensor(np.stack([1 - pv, pv], 1)).clamp_min(1e-7)).float().to(device),
                           torch.as_tensor(yva, device=device)).item()
        m = metrics_at(yva, pv, 0.5)
        rec = {"epoch": ep, "train_loss": tot / (n // bs * bs), "val_loss": vl, "seconds": time.time() - t0,
               **{f"val_{k}": v for k, v in m.items()}}
        hist.append(rec)
        if verbose:
            print(f"  ep {ep:02d} | train_loss {rec['train_loss']:.4f} | val_loss {vl:.4f} | val MCC {m['mcc']:.4f} "
                  f"| val AUC {m['roc_auc']:.4f} | {rec['seconds']:.1f}s", flush=True)
        if m["mcc"] > best["mcc"]:
            best.update(mcc=m["mcc"], epoch=ep, probs=pv,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        if on_epoch:
            on_epoch(ep, m)
    return best, hist


# ------------------------------------------------------------ Optuna search
def make_storage(path: Path):
    """Resumable Optuna storage WITHOUT SQLite/SQLAlchemy.

    Windows Application Control (Smart App Control) blocks SQLAlchemy's compiled
    DLLs on some laptops, so trials are logged to a plain-text journal file
    instead. Falls back to in-memory storage (no resume) if that also fails.
    """
    import optuna
    path = str(path)
    try:
        from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock   # optuna >= 4.0
        return optuna.storages.JournalStorage(JournalFileBackend(path, lock_obj=JournalFileOpenLock(path)))
    except ImportError:
        pass
    try:
        from optuna.storages import JournalFileOpenLock, JournalFileStorage           # optuna 3.x
        return optuna.storages.JournalStorage(JournalFileStorage(path, lock_obj=JournalFileOpenLock(path)))
    except Exception as e:  # noqa: BLE001
        print("WARNING: journal storage unavailable, using in-memory storage (no resume):", e)
        return None


def run_search(exp, rows, cache_dir, out_root, n_trials=30, epochs=6, seed=42, workers=None,
               pretrained=True, timeout_min=None):
    """Bayesian search on train/val only. `rows` = manifest rows (test rows are ignored)."""
    import optuna
    from .space import baseline_trial_params, search_space

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(out_root) / f"experiment_{exp}"; out.mkdir(parents=True, exist_ok=True)
    tr, va = select(rows, "train"), select(rows, "val")
    tc = TensorCache(cache_dir, workers)

    def objective(trial):
        p = search_space(trial, exp)
        print(f"\n=== Exp {exp} | trial {trial.number} ===\n{json.dumps(p)}", flush=True)
        Xtr = tc.get(column(tr, "cache_key"), exp, p, "train"); Xva = tc.get(column(va, "cache_key"), exp, p, "val")

        def on_epoch(ep, m):
            trial.report(m["mcc"] + 0.01 * m["roc_auc"], ep)
            if trial.should_prune():
                raise optuna.TrialPruned()

        t0 = time.time()
        best, hist = train_fast(Xtr, labels(tr), Xva, labels(va), p, epochs, device, seed, pretrained, on_epoch)
        auc = [h["val_roc_auc"] for h in hist if h["epoch"] == best["epoch"]][0]
        trial.set_user_attr("val_mcc", best["mcc"]); trial.set_user_attr("val_auc", auc)
        trial.set_user_attr("best_epoch", best["epoch"]); trial.set_user_attr("minutes", (time.time() - t0) / 60)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return best["mcc"] + 0.01 * auc

    study = optuna.create_study(
        study_name=f"exp{exp}_fast", direction="maximize",
        storage=make_storage(out / "optuna_journal.log"), load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=8),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2))
    if len(study.trials) == 0:
        study.enqueue_trial(baseline_trial_params(exp))
    # A trial left RUNNING by a crash / shutdown can never finish: mark it FAILED so it is
    # ignored by the sampler and the plots (single-process study, so this is safe).
    for t in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study._storage.set_trial_state_values(t._trial_id, optuna.trial.TrialState.FAIL)
        print(f"  trial {t.number} was interrupted earlier -> marked FAILED, search resumes")
    done = len([t for t in study.trials if t.state.is_finished() and t.state != optuna.trial.TrialState.FAIL])
    print(f"  {done} trials already finished; running {max(0, n_trials - done)} more", flush=True)
    remaining = n_trials - done
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, timeout=timeout_min * 60 if timeout_min else None,
                       gc_after_trial=True)
    write_csv(out / "trials.csv", [{"trial": t.number, "state": t.state.name, "objective": t.value,
                                    **t.params, **t.user_attrs} for t in study.trials])
    full = search_space(optuna.trial.FixedTrial(study.best_trial.params), exp)
    save_json({"experiment": exp, "best_trial": study.best_trial.number, "objective": study.best_value,
               **study.best_trial.user_attrs, "params": full}, out / "best_params.json")
    return study, full


# ------------------------------------------------------------ final runs
def _subgroup(fn: str) -> str:
    return ("NORMAL2" if fn.startswith("NORMAL2-") else "IM" if fn.startswith("IM-")
            else "bacteria" if "bacteria" in fn else "virus" if "virus" in fn else "other")


def final_run(exp, rows, cache_dir, out_root, params, tag, seeds=(42,), epochs=10, min_sensitivity=0.99,
              workers=None, pretrained=True):
    """Retrain frozen params, calibrate threshold on val, evaluate test ONCE. Writes all checklist outputs."""
    from .report import plots, segmentation_outputs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p = dict(params); p.setdefault("cosine", False); p.setdefault("hflip", False)
    tr, va, te = select(rows, "train"), select(rows, "val"), select(rows, "test")
    tc = TensorCache(cache_dir, workers)
    t0 = time.perf_counter(); Xtr = tc.get(column(tr, "cache_key"), exp, p, "train")
    prep_ms = 1e3 * (time.perf_counter() - t0) / len(tr)
    Xva = tc.get(column(va, "cache_key"), exp, p, "val")
    yv, yt = labels(va), labels(te)
    results = []
    for seed in seeds:
        out = Path(out_root) / f"experiment_{exp}" / f"final_{tag}" / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)
        save_json({"params": p, "seed": seed, "epochs": epochs}, out / "config.json")
        best, hist = train_fast(Xtr, labels(tr), Xva, yv, p, epochs, device, seed, pretrained)
        torch.save({"epoch": best["epoch"], "model_state_dict": best["state"], "params": p, "seed": seed,
                    "experiment": exp}, out / "best_checkpoint.pth")
        write_csv(out / "training_history.csv", hist)
        pv = best["probs"]
        thr = calibrate_threshold(yv, pv, min_sensitivity)          # validation only

        # ---------------- the ONLY test-set inference
        model = build_model(p, pretrained=False).to(device).to(memory_format=torch.channels_last)
        model.load_state_dict(best["state"])
        Xte = tc.get(column(te, "cache_key"), exp, p, "test")
        if device.type == "cuda": torch.cuda.synchronize()
        t1 = time.perf_counter(); pt = _predict(model, Xte, device)
        if device.type == "cuda": torch.cuda.synchronize()
        cls_ms = 1e3 * (time.perf_counter() - t1) / len(te)
        res = {"experiment": exp, "config": tag, "seed": seed, "best_epoch": best["epoch"],
               "calibrated_threshold": thr, "val_at_0.5": metrics_at(yv, pv, 0.5),
               "val_at_calibrated": metrics_at(yv, pv, thr), "test_at_0.5": metrics_at(yt, pt, 0.5),
               "test_at_calibrated": metrics_at(yt, pt, thr),
               "preprocess_ms_per_image_cpu": prep_ms, "classification_ms_per_image_gpu_batched": cls_ms,
               "train_minutes": sum(h["seconds"] for h in hist) / 60}

        pred = []
        for r, y, pr in zip(te, yt, pt):
            p05, pc = int(pr >= 0.5), int(pr >= thr)
            err = "FALSE_POSITIVE" if (y == 0 and p05 == 1) else "FALSE_NEGATIVE" if (y == 1 and p05 == 0) else "CORRECT"
            pred.append({"filename": r["filename"], "class": r["class"], "label": int(y),
                         "pneumonia_probability": round(float(pr), 6), "pred_0.5": p05, "pred_calibrated": pc,
                         "error_0.5": err, "subgroup": _subgroup(r["filename"])})
        write_csv(out / "test_predictions.csv", pred)
        write_csv(out / "misclassified_test_images.csv", [d for d in pred if d["error_0.5"] != "CORRECT"])
        write_csv(out / "validation_predictions.csv",
                  [{"filename": r["filename"], "label": int(y), "pneumonia_probability": round(float(q), 6)}
                   for r, y, q in zip(va, yv, pv)])
        sub = []
        for g in sorted({d["subgroup"] for d in pred}):
            d = [x for x in pred if x["subgroup"] == g]
            sub.append({"subgroup": g, "n": len(d), "errors": sum(x["error_0.5"] != "CORRECT" for x in d),
                        "accuracy": round(np.mean([x["error_0.5"] == "CORRECT" for x in d]), 4),
                        "mean_probability": round(float(np.mean([x["pneumonia_probability"] for x in d])), 4)})
        write_csv(out / "subgroup_performance.csv", sub)

        plots(out, hist, yt, pt, thr)
        if exp == "C" and seed == seeds[0]:
            res["mask_postprocess_ms_per_image_512"] = 1e3 * segmentation_outputs(cache_dir, rows, p, out)
        save_json(res, out / "final_metrics.json")
        results.append(res)
        print(f"[{exp} {tag} seed {seed}] test MCC@0.5 {res['test_at_0.5']['mcc']:.4f} | "
              f"spec {res['test_at_0.5']['specificity']:.4f} | sens {res['test_at_0.5']['sensitivity']:.4f} | "
              f"thr {thr:.3f} -> MCC {res['test_at_calibrated']['mcc']:.4f}", flush=True)
        if device.type == "cuda":
            del model; torch.cuda.empty_cache()
    return results


RECORDED = {
    "Exp B recorded": dict(accuracy=0.8045, balanced_accuracy=0.7410, precision=0.7638, sensitivity=0.9949,
                           specificity=0.4872, f1=0.8641, mcc=0.5999, roc_auc=0.9500, fp=120, fn=2),
    "Exp C recorded": dict(accuracy=0.8926, balanced_accuracy=0.8577, precision=0.8549, sensitivity=0.9974,
                           specificity=0.7179, f1=0.9207, mcc=0.7793, roc_auc=0.9646, fp=66, fn=1),
}
METRICS = ["accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1", "mcc", "roc_auc",
           "fp", "fn"]


def master_table(out_root, save_to: Path | None = None) -> list[dict]:
    """One row per metric; one column per run (recorded + every final run found, mean ± sd over seeds)."""
    cols = {k: {m: f"{v[m]:.4f}" if isinstance(v[m], float) else str(v[m]) for m in METRICS}
            for k, v in RECORDED.items()}
    groups: dict = {}
    for f in sorted(Path(out_root).glob("experiment_*/final_*/seed_*/final_metrics.json")):
        r = json.loads(f.read_text()); groups.setdefault((r["experiment"], r["config"]), []).append(r)
    for (exp, tag), rs in sorted(groups.items()):
        for which, lab in [("test_at_0.5", "thr 0.5"), ("test_at_calibrated", "val-calibrated thr")]:
            col = {}
            for m in METRICS:
                v = np.array([r[which][m] for r in rs], float)
                col[m] = f"{v.mean():.4f}" + (f" ± {v.std(ddof=1):.4f}" if len(v) > 1 else "")
            cols[f"Exp {exp} {tag} ({lab}, {len(rs)} seed{'s' if len(rs) > 1 else ''})"] = col
    table = [{"metric": m, **{name: c[m] for name, c in cols.items()}} for m in METRICS]
    if save_to:
        write_csv(save_to, table)
    return table


def print_table(table: list[dict]) -> None:
    """Plain-text table (no pandas). Prints one block per column for readability."""
    names = [k for k in table[0] if k != "metric"]
    w = max(len(r["metric"]) for r in table)
    for n in names:
        print(f"\n{n}")
        for r in table:
            print(f"  {r['metric']:<{w}}  {r[n]}")
