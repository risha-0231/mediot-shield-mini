import numpy as np
import pandas as pd
import pytest

from mediot_shield import config as cfg
from mediot_shield.simulator import ATTACKS, BENIGN, FleetSimulator


def test_same_seed_gives_identical_telemetry():
    a = FleetSimulator(4, seed=3).run(400)
    b = FleetSimulator(4, seed=3).run(400)
    pd.testing.assert_frame_equal(a, b)


def test_records_have_required_signals_including_network_traffic():
    df = FleetSimulator(3, seed=1).run(50)
    for col in cfg.SIGNALS + ["label", "scenario", "device_id", "tick"]:
        assert col in df.columns
    assert {"bytes_out", "packets_out", "dest_count"} <= set(cfg.NETWORK_SIGNALS)
    assert (df[cfg.SIGNALS] > 0).all().all()


def test_no_scenarios_during_calibration():
    df = FleetSimulator(6, seed=2).run(cfg.CALIBRATION_TICKS + 40)
    early = df[df["tick"] < cfg.CALIBRATION_TICKS]
    assert (early["scenario"] == "").all() and (early["label"] == 0).all()


def test_labels_match_scenarios():
    df = FleetSimulator(6, seed=4).run(1500)
    assert (df.loc[df["scenario"] == BENIGN, "label"] == 0).all()   # benign bursts are never malicious
    assert (df.loc[df["label"] == 1, "scenario"].isin(ATTACKS)).all()
    assert df["label"].sum() > 0


@pytest.mark.parametrize("scenario", ATTACKS + (BENIGN,))
def test_inject_starts_the_scenario_now(scenario):
    sim = FleetSimulator(2, seed=5, attack_rate=0.0, benign_rate=0.0)
    for _ in range(10):
        sim.step()
    sim.inject("PM-01", scenario, duration=30)
    rec = [r for r in sim.step() if r["device_id"] == "PM-01"][0]
    assert rec["scenario"] == scenario


def test_inject_unknown_device_raises():
    with pytest.raises(KeyError):
        FleetSimulator(2, seed=0).inject("XX-99", "port_scan")


def test_exfiltration_raises_outbound_traffic():
    sim = FleetSimulator(1, seed=6, attack_rate=0.0, benign_rate=0.0)
    normal = np.mean([sim.step()[0]["bytes_out"] for _ in range(100)])
    sim.inject("PM-01", "exfiltration", duration=40)
    attack = np.mean([sim.step()[0]["bytes_out"] for _ in range(30)])
    assert attack > 2 * normal
