"""Turn telemetry into detector features, using the same streaming code as the live path."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as cfg
from .detectors import IF_INPUT_NAMES, DeviceMonitor
from .simulator import ATTACKS

KL_NAMES = [f"kl_{s}" for s in cfg.SIGNALS]
CUSUM_NAMES = [f"cusum_{s}" for s in cfg.SIGNALS]
DIR_NAMES = [f"dir_{s}" for s in cfg.SIGNALS]

# Inputs of the XGBoost trust model: one Isolation Forest score plus KL and CUSUM per signal.
FEATURE_NAMES = ["if_score"] + KL_NAMES + CUSUM_NAMES

META_COLUMNS = ["tick", "device_id", "label", "scenario", "episode"]


def extract_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Replay each device's telemetry through a DeviceMonitor.

    Returns one row per post-calibration tick with the Isolation Forest inputs,
    KL and CUSUM values, CUSUM directions and the ground-truth metadata.
    """
    parts = []
    columns = IF_INPUT_NAMES + KL_NAMES + CUSUM_NAMES + DIR_NAMES
    for device_id, g in df.groupby("device_id", sort=False):
        g = g.sort_values("tick").reset_index(drop=True)
        monitor = DeviceMonitor(str(device_id))
        rows, kept = [], []
        for i, x in enumerate(g[cfg.SIGNALS].to_numpy(float)):
            out = monitor.update(x)
            if out is None:
                continue
            rows.append(np.concatenate([out.if_input, out.kl, out.cusum, out.direction]))
            kept.append(i)
        if not rows:
            continue
        feats = pd.DataFrame(np.vstack(rows), columns=columns)
        meta = g.loc[kept, [c for c in META_COLUMNS if c in g.columns]].reset_index(drop=True)
        parts.append(pd.concat([meta, feats], axis=1))
    return pd.concat(parts, ignore_index=True)


def _recent_attack(meta: pd.DataFrame) -> pd.Series:
    """True if an attack scenario is active now or was active within the last WINDOW ticks."""
    active = meta["scenario"].isin(ATTACKS).astype(float)
    recent = (active.groupby(meta["device_id"])
                    .transform(lambda s: s.rolling(cfg.WINDOW, min_periods=1).max()))
    return recent.astype(bool)


def clean_mask(meta: pd.DataFrame) -> np.ndarray:
    """Rows with no attack influence at all. Used to fit the unsupervised Isolation Forest."""
    return ~_recent_attack(meta).to_numpy()


def ambiguous_mask(meta: pd.DataFrame) -> np.ndarray:
    """Rows labelled 0 that still carry attack influence: the quiet start of a slow leak and
    the recovery period while the sliding window flushes. They are excluded from training and
    from tick-level metrics because neither label is fair for them."""
    return (_recent_attack(meta) & (meta["label"] == 0)).to_numpy()


def feature_matrix(raw_with_if: pd.DataFrame) -> np.ndarray:
    return raw_with_if[FEATURE_NAMES].to_numpy(float)
