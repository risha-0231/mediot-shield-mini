import numpy as np
import pandas as pd

from mediot_shield import config as cfg
from mediot_shield.explain import describe
from mediot_shield.features import FEATURE_NAMES
from mediot_shield.pipeline import FleetMonitor, score_dataframe
from mediot_shield.simulator import FleetSimulator
from mediot_shield.trust import TrustEngine


def test_live_scoring_matches_batch_scoring(engine):
    df = FleetSimulator(3, seed=123).run(600)
    batch = score_dataframe(engine, df)
    fleet = FleetMonitor(engine, explain=False)
    rows = []
    for _, tick_df in df.groupby("tick"):
        for s in fleet.process_tick(tick_df.to_dict("records")):
            if not s.calibrating:
                rows.append((s.device_id, s.tick, s.trust))
    live = pd.DataFrame(rows, columns=["device_id", "tick", "trust_live"])
    merged = batch.merge(live, on=["device_id", "tick"])
    assert len(merged) == len(live) > 0
    assert (merged["trust"] - merged["trust_live"]).abs().max() < 0.06   # live rounds to 0.1


def test_trust_is_between_0_and_100_and_devices_start_trusted(engine):
    df = FleetSimulator(3, seed=5, attack_rate=0.0, benign_rate=0.0).run(400)
    scored = score_dataframe(engine, df)
    assert scored["trust"].between(0, 100).all()
    assert scored["trust"].median() > 90


def test_injected_attacks_lower_trust_and_get_an_explanation(engine):
    sim = FleetSimulator(6, seed=42, attack_rate=0.0, benign_rate=0.0)
    fleet = FleetMonitor(engine)
    for _ in range(cfg.CALIBRATION_TICKS + 30):
        fleet.process_tick(sim.step())
    sim.inject("PM-01", "exfiltration", duration=60)
    sim.inject("VT-03", "sensor_spoof", duration=90)
    latest = {}
    for _ in range(45):
        for s in fleet.process_tick(sim.step()):
            latest[s.device_id] = s
    for device in ("PM-01", "VT-03"):
        assert latest[device].severity in ("Suspicious", "Critical")
        assert latest[device].trust < cfg.ALERT_TRUST
        assert latest[device].explanation and latest[device].factors
    assert latest["IP-02"].severity == "Trusted"          # an untouched device stays trusted


def test_engine_round_trips_through_disk(engine, tmp_path):
    engine.save(tmp_path)
    loaded = TrustEngine.load(tmp_path)
    x = np.random.default_rng(0).random((5, len(FEATURE_NAMES)))
    np.testing.assert_allclose(engine.predict_proba(x), loaded.predict_proba(x))


def test_severity_hysteresis_stops_flicker():
    assert cfg.severity_for(59) == "Suspicious"
    assert cfg.severity_for(62, previous="Suspicious") == "Suspicious"   # improving, not enough headroom
    assert cfg.severity_for(66, previous="Suspicious") == "Watch"        # cleared the band by 5
    assert cfg.severity_for(40, previous="Watch") == "Suspicious"        # getting worse is immediate
    assert cfg.severity_for(95, previous="Critical") == "Trusted"        # big recoveries are not delayed


def test_describe_names_the_signal_and_the_detector():
    factors = [("cusum_bytes_out", 2.0), ("kl_reading", 1.2), ("kl_bytes_out", 1.0), ("if_score", 0.9)]
    direction = np.ones(len(cfg.SIGNALS))
    text = describe(factors, direction)
    assert "Outbound traffic steadily rising (CUSUM)" in text
    assert "sensor readings look abnormal (KL)" in text
    assert text.count("outbound traffic") + text.count("Outbound traffic") == 1   # one reason per signal
    assert describe([("if_score", 0.01)]) .startswith("Several small deviations")
