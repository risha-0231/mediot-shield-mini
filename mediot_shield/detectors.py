"""Detector layer: per-device baselines, CUSUM, KL-divergence and Isolation Forest.

``DeviceMonitor`` is the single streaming implementation.  Batch feature
extraction (for training and evaluation) just replays a DataFrame through the
same class, so the live dashboard and the offline metrics can never disagree.

Each device first spends ``CALIBRATION_TICKS`` learning its own normal
behaviour (mean, spread and value distribution per signal).  After that, every
tick produces:

* ``z``           the current reading in baseline standard deviations
* ``win_mean/std`` window statistics of ``z`` (inputs to Isolation Forest)
* ``kl``          KL-divergence of the recent window vs the baseline distribution
* ``cusum_pos/neg`` one-sided cumulative sums that catch small persistent shifts
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest

from . import config as cfg

N_SIGNALS = len(cfg.SIGNALS)
N_BINS = len(cfg.KL_EDGES) + 1


@dataclass
class MonitorOutput:
    z: np.ndarray
    win_mean: np.ndarray
    win_std: np.ndarray
    kl: np.ndarray
    cusum_pos: np.ndarray
    cusum_neg: np.ndarray

    @property
    def cusum(self) -> np.ndarray:
        """Strength of the strongest one-sided shift per signal (direction is kept separately)."""
        return np.maximum(self.cusum_pos, self.cusum_neg)

    @property
    def direction(self) -> np.ndarray:
        """+1 if the signal is drifting up, -1 if down."""
        return np.where(self.cusum_pos >= self.cusum_neg, 1, -1)

    @property
    def if_input(self) -> np.ndarray:
        return np.concatenate([self.z, self.win_mean, self.win_std])


IF_INPUT_NAMES = ([f"z_{s}" for s in cfg.SIGNALS]
                  + [f"wmean_{s}" for s in cfg.SIGNALS]
                  + [f"wstd_{s}" for s in cfg.SIGNALS])


def _bin_probs(counts: np.ndarray, total: float) -> np.ndarray:
    """Smoothed bin probabilities; ``counts`` has shape (signals, bins)."""
    return (counts + cfg.KL_ALPHA) / (total + cfg.KL_ALPHA * N_BINS)


class DeviceMonitor:
    """Streaming detectors for one device."""

    def __init__(self, device_id: str, window: int = cfg.WINDOW,
                 calibration_ticks: int = cfg.CALIBRATION_TICKS):
        self.device_id = device_id
        self.window = window
        self.calibration_ticks = calibration_ticks
        self._calib: list[np.ndarray] = []
        self.mu: np.ndarray | None = None
        self.sigma: np.ndarray | None = None
        self._ref_probs: np.ndarray | None = None
        self._z_window: deque[np.ndarray] = deque(maxlen=window)
        self._bin_window: deque[np.ndarray] = deque(maxlen=window)
        self._counts = np.zeros((N_SIGNALS, N_BINS))
        self._cusum_pos = np.zeros(N_SIGNALS)
        self._cusum_neg = np.zeros(N_SIGNALS)

    @property
    def calibrated(self) -> bool:
        return self.mu is not None

    @property
    def calibration_progress(self) -> float:
        return 1.0 if self.calibrated else len(self._calib) / self.calibration_ticks

    # -- helpers -------------------------------------------------------------
    def _bins(self, z: np.ndarray) -> np.ndarray:
        return np.searchsorted(cfg.KL_EDGES, z)  # bin index 0..N_BINS-1 per signal

    def _push_window(self, z: np.ndarray) -> None:
        b = self._bins(z)
        if len(self._bin_window) == self.window:
            old = self._bin_window[0]
            self._counts[np.arange(N_SIGNALS), old] -= 1
        self._counts[np.arange(N_SIGNALS), b] += 1
        self._bin_window.append(b)
        self._z_window.append(z)

    def _finish_calibration(self) -> None:
        data = np.vstack(self._calib)
        self.mu = data.mean(axis=0)
        self.sigma = np.maximum(data.std(axis=0), 1e-6)
        z = (data - self.mu) / self.sigma
        bins = self._bins(z)
        ref_counts = np.zeros((N_SIGNALS, N_BINS))
        for s in range(N_SIGNALS):
            ref_counts[s] = np.bincount(bins[:, s], minlength=N_BINS)
        self._ref_probs = _bin_probs(ref_counts, len(z))
        for row in z[-self.window:]:  # prime the window with the most recent normal behaviour
            self._push_window(row)
        self._calib = []

    # -- main entry ----------------------------------------------------------
    def update(self, x: np.ndarray) -> MonitorOutput | None:
        """Feed one tick (raw signals in ``cfg.SIGNALS`` order). None while calibrating."""
        x = np.asarray(x, dtype=float)
        if not self.calibrated:
            self._calib.append(x)
            if len(self._calib) >= self.calibration_ticks:
                self._finish_calibration()
            return None

        z = (x - self.mu) / self.sigma
        self._push_window(z)
        self._cusum_pos = np.minimum(np.maximum(0.0, self._cusum_pos + z - cfg.CUSUM_K), cfg.CUSUM_CAP)
        self._cusum_neg = np.minimum(np.maximum(0.0, self._cusum_neg - z - cfg.CUSUM_K), cfg.CUSUM_CAP)

        win = np.asarray(self._z_window)
        p = _bin_probs(self._counts, len(self._bin_window))
        kl = np.sum(p * np.log(p / self._ref_probs), axis=1)
        return MonitorOutput(z=z, win_mean=win.mean(axis=0), win_std=win.std(axis=0), kl=kl,
                             cusum_pos=self._cusum_pos.copy(), cusum_neg=self._cusum_neg.copy())


class IsolationDetector:
    """Unsupervised outlier score. Higher means more unusual."""

    def __init__(self, n_estimators: int = 200, random_state: int = 0):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=random_state,
                                     contamination="auto", n_jobs=1)

    def fit(self, x: np.ndarray) -> "IsolationDetector":
        self.model.fit(x)
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x)
        return -self.model.score_samples(x)
