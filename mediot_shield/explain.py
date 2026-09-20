"""SHAP explanations: why is this device less trustworthy right now?

SHAP values for the XGBoost trust model are in log-odds of "compromised".  A positive
value pushes the device towards low trust, so the largest positive contributions
are the reasons we show.
"""
from __future__ import annotations

import numpy as np

from . import config as cfg
from .features import FEATURE_NAMES
from .trust import TrustEngine

# KL-divergence says "the distribution of this signal has changed".
KL_PHRASE = {
    "bytes_out": "outbound traffic volume has shifted",
    "packets_out": "packet rate pattern has changed",
    "dest_count": "destination pattern has changed",
    "reading": "sensor readings look abnormal",
    "latency_ms": "response latency pattern has changed",
}
CUSUM_PHRASE = {  # CUSUM says "this signal is moving steadily in one direction"
    "bytes_out": "outbound traffic steadily {d}",
    "packets_out": "packet rate steadily {d}",
    "dest_count": "destination count steadily {d}",
    "reading": "sensor reading steadily {d}",
    "latency_ms": "response latency steadily {d}",
}
IF_PHRASE = "overall behaviour is unusual across signals"


class Explainer:
    def __init__(self, engine: TrustEngine):
        self.engine = engine
        self._shap = None
        try:
            import shap  # imported lazily so the CLI works even if SHAP is missing
            self._shap = shap.TreeExplainer(engine.model)
        except Exception:  # pragma: no cover - fallback path
            self._shap = None

    def contributions(self, features: np.ndarray) -> np.ndarray:
        """SHAP values (log-odds of compromise) for one feature row."""
        x = np.atleast_2d(features)
        if self._shap is not None:
            values = self._shap.shap_values(x)
            values = np.asarray(values[1] if isinstance(values, list) else values)
            return values.reshape(-1)[: len(FEATURE_NAMES)]
        # Fallback: XGBoost's built-in exact TreeSHAP values (last column is the bias term).
        import xgboost as xgb
        contribs = self.engine.model.get_booster().predict(xgb.DMatrix(x, feature_names=FEATURE_NAMES),
                                                           pred_contribs=True)
        return np.asarray(contribs)[0, :-1]

    def factors(self, features: np.ndarray) -> list[tuple[str, float]]:
        """All features sorted by how strongly they push towards low trust."""
        values = self.contributions(features)
        order = np.argsort(-values)
        return [(FEATURE_NAMES[i], float(values[i])) for i in order]


def describe(factors: list[tuple[str, float]], direction: np.ndarray | None = None,
             top_k: int = 2, min_contribution: float = 0.5) -> str:
    """Turn the strongest SHAP factors into one short sentence.

    Signal-specific reasons (KL, CUSUM) come first, at most one per signal.  The generic
    Isolation Forest reason is only used to fill remaining slots.
    """
    phrases: list[str] = []
    used_signals: set[str] = set()
    if_value = 0.0
    for name, value in factors:  # already sorted, strongest push towards low trust first
        if value < min_contribution:
            break
        if name == "if_score":
            if_value = value
            continue
        kind, signal = name.split("_", 1)
        if signal in used_signals or len(phrases) >= top_k:
            continue
        used_signals.add(signal)
        if kind == "kl":
            phrases.append(f"{KL_PHRASE[signal]} (KL)")
        else:
            up = True if direction is None else bool(direction[cfg.SIGNALS.index(signal)] > 0)
            phrases.append(f"{CUSUM_PHRASE[signal].format(d='rising' if up else 'falling')} (CUSUM)")
    if len(phrases) < top_k and if_value >= min_contribution:
        phrases.append(f"{IF_PHRASE} (Isolation Forest)")
    if not phrases:
        return "Several small deviations from this device's normal behaviour"
    text = "; ".join(phrases)
    return text[0].upper() + text[1:]


def feature_label(name: str) -> str:
    """Readable label for a trust-model feature, used by the dashboard's SHAP chart."""
    if name == "if_score":
        return "Overall behaviour (Isolation Forest)"
    kind, signal = name.split("_", 1)
    noun = cfg.SIGNAL_NOUN[signal].capitalize()
    return f"{noun} shift (KL)" if kind == "kl" else f"{noun} drift (CUSUM)"
