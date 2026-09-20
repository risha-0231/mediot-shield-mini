"""End-to-end scoring: telemetry in, trust score + severity + explanation out."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as cfg
from .detectors import DeviceMonitor
from .explain import Explainer, describe
from .features import extract_raw, feature_matrix
from .trust import TrustEngine


def smooth_step(previous: float | None, p: float) -> float:
    """One step of the asymmetric exponential average (see config.SMOOTH_UP / SMOOTH_DOWN)."""
    if previous is None:
        return p
    alpha = cfg.SMOOTH_UP if p > previous else cfg.SMOOTH_DOWN
    return alpha * p + (1 - alpha) * previous


@dataclass
class DeviceStatus:
    device_id: str
    tick: int
    calibrating: bool
    calibration_progress: float
    trust: float | None = None
    severity: str = "Calibrating"
    p_compromised: float | None = None
    explanation: str = ""
    factors: list[tuple[str, float]] = field(default_factory=list)
    z: dict[str, float] = field(default_factory=dict)
    raw: dict[str, float] = field(default_factory=dict)


class FleetMonitor:
    """Scores a live stream one tick at a time.

    Detectors run per device; the Isolation Forest score, KL and CUSUM values then go
    through XGBoost.  Asymmetric smoothing (fast down, slow up) keeps trust from flickering.
    SHAP is only computed for devices that are not fully trusted, to keep the loop cheap.
    """

    def __init__(self, engine: TrustEngine, explain: bool = True):
        self.engine = engine
        self.explainer = Explainer(engine) if explain else None
        self._monitors: dict[str, DeviceMonitor] = {}
        self._ema: dict[str, float] = {}
        self._severity: dict[str, str] = {}

    def process(self, record: dict) -> DeviceStatus:
        return self.process_tick([record])[0]

    def process_tick(self, records: list[dict]) -> list[DeviceStatus]:
        """Score one tick for all devices; model calls are batched across devices."""
        statuses: list[DeviceStatus | None] = [None] * len(records)
        pending = []  # (position, record, raw signals, monitor output)
        for i, record in enumerate(records):
            device_id = record["device_id"]
            monitor = self._monitors.setdefault(device_id, DeviceMonitor(device_id))
            raw = {s: float(record[s]) for s in cfg.SIGNALS}
            out = monitor.update(np.array([raw[s] for s in cfg.SIGNALS]))
            if out is None:
                statuses[i] = DeviceStatus(device_id, record["tick"], True,
                                           monitor.calibration_progress, raw=raw)
            else:
                pending.append((i, record, raw, out))

        if pending:
            outs = [item[3] for item in pending]
            if_scores = self.engine.iforest.score(np.vstack([o.if_input for o in outs]))
            features = np.column_stack([if_scores, np.vstack([o.kl for o in outs]),
                                        np.vstack([o.cusum for o in outs])])
            probs = self.engine.predict_proba(features)
            for k, (i, record, raw, out) in enumerate(pending):
                statuses[i] = self._finish(record, raw, out, features[k], float(probs[k]))
        return statuses  # type: ignore[return-value]

    def _finish(self, record: dict, raw: dict, out, features: np.ndarray, p: float) -> DeviceStatus:
        device_id = record["device_id"]
        smoothed = smooth_step(self._ema.get(device_id), p)
        self._ema[device_id] = smoothed

        trust = 100.0 * (1.0 - smoothed)
        severity = cfg.severity_for(trust, self._severity.get(device_id))
        self._severity[device_id] = severity
        factors: list[tuple[str, float]] = []
        explanation = "Behaviour matches this device's normal baseline"
        if severity != "Trusted" and self.explainer is not None:
            factors = self.explainer.factors(features)
            explanation = describe(factors, out.direction)
        return DeviceStatus(device_id, record["tick"], False, 1.0, round(trust, 1), severity,
                            round(smoothed, 4), explanation, factors,
                            dict(zip(cfg.SIGNALS, out.z.round(2))), raw)


def _smooth_series(values: pd.Series) -> pd.Series:
    out, prev = [], None
    for p in values.to_numpy(float):
        prev = smooth_step(prev, p)
        out.append(prev)
    return pd.Series(out, index=values.index)


def score_dataframe(engine: TrustEngine, df: pd.DataFrame) -> pd.DataFrame:
    """Batch scoring of a full telemetry DataFrame, identical in logic to FleetMonitor."""
    raw = engine.add_if_score(extract_raw(df))
    raw["p_raw"] = engine.predict_proba(feature_matrix(raw))
    raw = raw.sort_values(["device_id", "tick"]).reset_index(drop=True)
    raw["p"] = raw.groupby("device_id")["p_raw"].transform(_smooth_series)
    raw["trust"] = 100.0 * (1.0 - raw["p"])
    raw["severity"] = raw["trust"].map(cfg.severity_for)  # instantaneous (no hysteresis)
    return raw
