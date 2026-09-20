"""Trust engine: XGBoost fuses the detector outputs into a probability of compromise.

    trust score = 100 * (1 - P(compromised))

Training uses separate simulated runs for the two learned stages, so XGBoost never
sees Isolation Forest scores computed on the data the forest was fitted on:

    runs A  ->  fit Isolation Forest on clean behaviour only (unsupervised)
    runs B  ->  fit XGBoost on [IF score, KL, CUSUM] with ground-truth labels
"""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from xgboost import XGBClassifier

from . import config as cfg
from .detectors import IF_INPUT_NAMES, IsolationDetector
from .features import FEATURE_NAMES, ambiguous_mask, clean_mask, extract_raw, feature_matrix
from .simulator import FleetSimulator


def iforest_scored(iforest: IsolationDetector, raw: pd.DataFrame) -> pd.DataFrame:
    """Add the Isolation Forest anomaly score column to a raw feature table."""
    out = raw.copy()
    out["if_score"] = iforest.score(out[IF_INPUT_NAMES].to_numpy(float))
    return out


class TrustEngine:
    def __init__(self, iforest: IsolationDetector, model: XGBClassifier, meta: dict | None = None):
        self.iforest = iforest
        self.model = model
        self.meta = meta or {}

    def add_if_score(self, raw: pd.DataFrame) -> pd.DataFrame:
        return iforest_scored(self.iforest, raw)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Probability of compromise for feature rows in ``FEATURE_NAMES`` order."""
        return self.model.predict_proba(np.atleast_2d(features))[:, 1]

    def save(self, model_dir: Path | str = cfg.DEFAULT_MODEL_DIR) -> Path:
        path = Path(model_dir)
        path.mkdir(parents=True, exist_ok=True)
        target = path / cfg.MODEL_FILENAME
        joblib.dump({"iforest": self.iforest, "model": self.model, "meta": self.meta}, target)
        return target

    @classmethod
    def load(cls, model_dir: Path | str = cfg.DEFAULT_MODEL_DIR) -> "TrustEngine":
        target = Path(model_dir) / cfg.MODEL_FILENAME
        if not target.exists():
            raise FileNotFoundError(f"No trained model at {target}. Run `mediot train` first.")
        blob = joblib.load(target)
        return cls(blob["iforest"], blob["model"], blob.get("meta"))

    @classmethod
    def exists(cls, model_dir: Path | str = cfg.DEFAULT_MODEL_DIR) -> bool:
        return (Path(model_dir) / cfg.MODEL_FILENAME).exists()


def train_engine(n_if_runs: int = 4, n_xgb_runs: int = 8, ticks: int = 1500, n_devices: int = 6,
                 seed: int = 0, log=print) -> TrustEngine:
    """Simulate training data, fit both learned stages and return the engine."""
    started = time.time()

    # Stage 1: Isolation Forest on clean behaviour from its own runs.
    if_raw = pd.concat(
        [extract_raw(FleetSimulator(n_devices, seed=seed + i).run(ticks)) for i in range(n_if_runs)],
        ignore_index=True)
    clean = if_raw[clean_mask(if_raw)]
    iforest = IsolationDetector(random_state=seed).fit(clean[IF_INPUT_NAMES].to_numpy(float))
    log(f"[1/2] Isolation Forest fitted on {len(clean):,} clean windows from {n_if_runs} runs")

    # Stage 2: XGBoost on fresh runs, so the IF scores it sees are out-of-sample.
    xgb_runs = []
    for i in range(n_xgb_runs):
        raw = extract_raw(FleetSimulator(n_devices, seed=seed + 1000 + i).run(ticks))
        raw["run"] = i
        xgb_runs.append(raw)
    xgb_raw = pd.concat(xgb_runs, ignore_index=True)
    xgb_raw = iforest_scored(iforest, xgb_raw)
    usable = xgb_raw[~ambiguous_mask(xgb_raw)]

    holdout_runs = 2  # last runs are held out for a quick validation number
    train = usable[usable["run"] < n_xgb_runs - holdout_runs]
    valid = usable[usable["run"] >= n_xgb_runs - holdout_runs]
    model = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.9,
                          colsample_bytree=0.9, min_child_weight=3, reg_lambda=1.5,
                          eval_metric="logloss", tree_method="hist", n_jobs=1, random_state=seed)
    model.fit(feature_matrix(train), train["label"].to_numpy())
    p_valid = model.predict_proba(feature_matrix(valid))[:, 1]
    auc = float(roc_auc_score(valid["label"], p_valid))
    ll = float(log_loss(valid["label"], p_valid))
    log(f"[2/2] XGBoost fitted on {len(train):,} labelled ticks "
        f"({train['label'].mean():.1%} malicious); validation AUC {auc:.3f}, logloss {ll:.3f}")

    meta = {
        "features": FEATURE_NAMES,
        "seed": seed, "ticks": ticks, "devices": n_devices,
        "n_if_runs": n_if_runs, "n_xgb_runs": n_xgb_runs,
        "validation_auc": auc, "validation_logloss": ll,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    log(f"Training took {time.time() - started:.1f}s")
    return TrustEngine(iforest, model, meta)


def load_or_train(model_dir: Path | str = cfg.DEFAULT_MODEL_DIR, log=print) -> TrustEngine:
    """Load the saved engine, or train and save one on first use (takes about ten seconds)."""
    if TrustEngine.exists(model_dir):
        return TrustEngine.load(model_dir)
    log("No trained model found, training one now (about 10 seconds)...")
    engine = train_engine(log=log)
    engine.save(model_dir)
    return engine
