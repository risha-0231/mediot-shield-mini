"""Central settings. Everything tunable lives here so the demo is easy to tweak."""
from __future__ import annotations

from pathlib import Path

import numpy as np

# --- Telemetry signals (per device, one reading per tick) -------------------
SIGNALS = ["bytes_out", "packets_out", "dest_count", "reading", "latency_ms"]

# Human-readable names used in explanations and the dashboard.
SIGNAL_NOUN = {
    "bytes_out": "outbound traffic",
    "packets_out": "packet rate",
    "dest_count": "destination count",
    "reading": "sensor reading",
    "latency_ms": "response latency",
}
NETWORK_SIGNALS = ["bytes_out", "packets_out", "dest_count"]

# --- Detector settings ------------------------------------------------------
CALIBRATION_TICKS = 200   # clean ticks used to learn each device's own baseline
WINDOW = 50               # sliding window length for KL and Isolation Forest features
CUSUM_K = 0.5             # CUSUM allowance (in baseline standard deviations)
CUSUM_CAP = 15.0          # cap so one long attack does not dominate the scale (also bounds recovery time)
KL_EDGES = np.array([-1.5, -0.75, 0.0, 0.75, 1.5])  # interior bin edges in z-space -> 6 bins
KL_ALPHA = 0.5            # additive smoothing so empty bins do not blow up the KL

# --- Trust score ------------------------------------------------------------
# Asymmetric smoothing of P(compromised): trust falls fast but recovers slowly, which suits a
# security tool and stops a borderline device from flickering between severities.
SMOOTH_UP = 0.5           # weight of the newest value when risk is rising
SMOOTH_DOWN = 0.15        # weight of the newest value when risk is falling
# (min trust, label). Checked top to bottom.
SEVERITY_BANDS = [(80, "Trusted"), (60, "Watch"), (35, "Suspicious"), (0, "Critical")]
ALERT_TRUST = 60          # trust below this counts as an alert (Suspicious or Critical)
SEVERITY_HYSTERESIS = 5   # to move to a better severity, trust must clear the band floor by this much

# --- Simulator --------------------------------------------------------------
ATTACK_EARLIEST = CALIBRATION_TICKS + WINDOW + 20  # first tick an attack may start
ATTACK_RATE = 1 / 220     # chance per idle tick that an attack starts
BENIGN_RATE = 1 / 150     # chance per idle tick that a harmless sync burst starts
COOLDOWN_TICKS = 40       # quiet time after any scenario ends

# --- Files ------------------------------------------------------------------
DEFAULT_MODEL_DIR = Path("models")
MODEL_FILENAME = "trust_engine.joblib"


def severity_for(trust: float, previous: str | None = None) -> str:
    """Severity label for a trust score.

    Getting worse is immediate.  Getting better needs ``SEVERITY_HYSTERESIS`` points of
    headroom above the band floor, so a device hovering near a boundary does not flicker.
    """
    labels = [label for _, label in SEVERITY_BANDS]
    prev_rank = labels.index(previous) if previous in labels else None
    for rank, (floor, label) in enumerate(SEVERITY_BANDS):
        if trust >= floor:
            if prev_rank is not None and rank < prev_rank and trust < floor + SEVERITY_HYSTERESIS:
                continue  # improving, but not by enough yet
            return label
    return labels[-1]
