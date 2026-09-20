import numpy as np
import pandas as pd

from mediot_shield import config as cfg
from mediot_shield.detectors import DeviceMonitor
from mediot_shield.features import extract_raw
from mediot_shield.simulator import FleetSimulator

S = len(cfg.SIGNALS)


def calibrated_monitor(seed=0):
    rng = np.random.default_rng(seed)
    mon = DeviceMonitor("T-01")
    for _ in range(cfg.CALIBRATION_TICKS):
        assert mon.update(rng.normal(50, 5, S)) is None      # silent while calibrating
    return mon, rng


def test_outputs_start_after_calibration():
    mon, rng = calibrated_monitor()
    assert mon.calibrated
    out = mon.update(rng.normal(50, 5, S))
    assert out is not None and out.kl.shape == (S,) and out.cusum.shape == (S,)


def test_cusum_is_non_negative_bounded_and_quiet_on_normal_data():
    mon, rng = calibrated_monitor()
    peaks = []
    for _ in range(300):
        out = mon.update(rng.normal(50, 5, S))
        assert (out.cusum >= 0).all() and (out.cusum <= cfg.CUSUM_CAP).all()
        peaks.append(out.cusum.max())
    assert np.median(peaks) < 5


def test_cusum_catches_a_small_persistent_shift():
    mon, rng = calibrated_monitor()
    for _ in range(80):                                        # +1 sd: too small for a spike detector
        out = mon.update(rng.normal(55, 5, S))
    assert out.cusum.min() > 5
    assert (out.direction == 1).all()


def test_cusum_recovers_after_the_shift_ends():
    mon, rng = calibrated_monitor()
    for _ in range(80):
        mon.update(rng.normal(60, 5, S))
    tail = []
    for i in range(100):
        out = mon.update(rng.normal(50, 5, S))
        if i >= 80:
            tail.append(out.cusum.max())
    # back to the same level as pure noise (typically 2-6), far below the cap it had reached
    assert np.median(tail) < cfg.CUSUM_CAP / 2


def test_kl_is_small_on_normal_data_and_large_on_distribution_change():
    mon, rng = calibrated_monitor()
    for _ in range(100):
        normal = mon.update(rng.normal(50, 5, S))
    for _ in range(60):                                        # same mean, spread collapses (flatline)
        flat = mon.update(rng.normal(50, 0.5, S))
    assert flat.kl.min() > 3 * normal.kl.max()


def test_batch_extraction_matches_streaming():
    df = FleetSimulator(2, seed=8).run(320)
    batch = extract_raw(df)
    mon = DeviceMonitor("PM-01")
    live = []
    for x in df[df.device_id == "PM-01"].sort_values("tick")[cfg.SIGNALS].to_numpy(float):
        out = mon.update(x)
        if out is not None:
            live.append(out.cusum)
    expected = batch[batch.device_id == "PM-01"][[f"cusum_{s}" for s in cfg.SIGNALS]].to_numpy()
    np.testing.assert_allclose(np.vstack(live), expected)
