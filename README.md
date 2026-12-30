# MedIoT Shield (mini)

A small, runnable rebuild of MedIoT Shield: **trust scores for medical IoT devices**, computed from live telemetry.
A simulator streams five signals per device (three of them network traffic). Three detectors watch each stream,
XGBoost fuses their outputs into a trust score, and SHAP says why a device lost trust.

```
$ mediot run --scripted --inject PM-01:exfiltration@300 --inject VT-03:sensor_spoof@320
[t= 300] >>> injected exfiltration on PM-01
[t= 303] PM-01  trust  60.6  WATCH      Packet rate steadily rising (CUSUM); outbound traffic volume has shifted (KL)
[t= 304] PM-01  trust  31.8  CRITICAL   Packet rate steadily rising (CUSUM); overall behaviour is unusual across signals (Isolation Forest)
[t= 340] VT-03  trust  37.0  SUSPICIOUS Sensor reading steadily rising (CUSUM)
```

![Dashboard](docs/dashboard.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .                                       # installs the `mediot` command

mediot train        # ~10 s: fits Isolation Forest + XGBoost on simulated data
mediot dashboard    # live Streamlit dashboard at http://localhost:8501
```

The dashboard and `mediot run` train a model automatically on first use if you skip `mediot train`.
Requires Python 3.10+.

## How it works

```mermaid
flowchart LR
    SIM["Simulator<br/>5 signals per device<br/>+ injected attacks"] --> CAL["Per-device baseline<br/>(first 200 ticks)"]
    CAL --> IF["Isolation Forest<br/>unusual combinations"]
    CAL --> KL["KL-divergence<br/>distribution drift"]
    CAL --> CU["CUSUM<br/>small persistent shifts"]
    IF --> XGB["XGBoost<br/>P(compromised)"]
    KL --> XGB
    CU --> XGB
    XGB --> TRUST["Trust score<br/>+ severity"]
    XGB --> SHAP["SHAP<br/>short explanation"]
```

**Signals per device:** outbound bytes/sec, outbound packets/sec, distinct destinations (network traffic),
a device-specific sensor reading (heart rate, flow rate, SpO2, ...) and response latency.

**Attack scenarios the simulator injects** (all labelled, so the fusion model can be trained and scored):

| Scenario | What changes | Detector that should notice |
|---|---|---|
| `exfiltration` | outbound bytes jump 3-5x, more destinations | Isolation Forest, CUSUM |
| `slow_leak` | outbound bytes creep up over ~100-160 ticks | CUSUM |
| `sensor_spoof` | readings flatline and shift (forged or replayed data) | KL-divergence |
| `port_scan` | many new destinations, tiny packets | Isolation Forest, CUSUM |
| `benign_sync` | short harmless traffic burst (label 0, a hard negative) | none, should not alert |

**Detectors** (`mediot_shield/detectors.py`). Each device first learns its own normal for 200 ticks. After that:
- **Isolation Forest** scores the current reading plus window mean/std of every signal ( unsupervised, fitted only on clean behavior ).
- **KL-divergence** compares the last 50 readings of each signal with that device's baseline distribution.
- **CUSUM** accumulates small deviations in each direction, capped so recovery after an attack stays quick.

**Trust engine** (`trust.py`). XGBoost takes 11 features (one Isolation Forest score, KL and CUSUM for each of the 5 signals)
and outputs P(compromised). `trust = 100 * (1 - P)`, smoothed (drops fast, recovers slowly).
Severity bands: Trusted ≥ 80, Watch ≥ 60, Suspicious ≥ 35, Critical below that. Improving a band needs 5 points of headroom so a device near a boundary does not flicker.

**Explanations** (`explain.py`). SHAP values for the XGBoost model. The strongest features pushing towards low trust become one sentence, one reason per signal, e.g. *"Outbound traffic steadily rising (CUSUM); destination count steadily rising (CUSUM)"*.

## Commands

| Command | What it does |
|---|---|
| `mediot simulate --ticks 1500 --out telemetry.csv` | write labelled telemetry to CSV |
| `mediot train` | train the two learned stages and save `models/trust_engine.joblib` |
| `mediot run` | stream live telemetry, print trust events (`--delay 1` for real time) |
| `mediot run --scripted --inject PM-01:exfiltration@300` | no random attacks, only the ones you inject (`--inject` can repeat) |
| `mediot evaluate` | score a held-out simulation and print the metrics below |
| `mediot dashboard` | Streamlit dashboard: fleet ledger, trust timeline, signal deviations, SHAP reasons, attack injection |

`python -m mediot_shield <command>` works without installing. Scenario names: `exfiltration`, `slow_leak`, `sensor_spoof`, `port_scan`, `benign_sync`.

## Results

From `mediot evaluate` ( held-out seed 9000, 6 devices, 3000 ticks, 14,491 scored ticks ):

```
Alert rule: trust < 60
  precision 0.980   recall 0.908   F1 0.943   false-alert rate on clean ticks 0.4%

Does fusion help? (ROC-AUC, higher is better)
  Isolation Forest alone                       0.914
  KL-divergence alone (max over signals)       0.922
  CUSUM alone (max over signals)               0.943
  Fused XGBoost (raw, same footing as above)   0.982
  Fused XGBoost trust score (smoothed)         0.975

Attack detection (delay counted from the first malicious tick)
  exfiltration   detected 13/13   median delay 2 ticks
  slow_leak      detected 5/5     median delay 8 ticks
  sensor_spoof   detected 8/8     median delay 19 ticks
  port_scan      detected 18/18   median delay 1 ticks

Harmless sync bursts flagged: 8/61
```

**These are synthetic-data numbers.** They show the pipeline behaves as designed, not how it would perform on real hospital networks.
Exact figures shift a little with library versions.

## Design notes

- **No leakage between learned stages.** Isolation Forest and XGBoost are trained on *different* simulated runs. If XGBoost saw Isolation Forest scores computed on the forest's own training data, it would learn to trust them too much.
- **Ambiguous ticks are excluded** from XGBoost training and from tick-level metrics: the quiet start of a slow leak and the ~50 ticks after any attack while the sliding window flushes. Neither label is fair for them.
- **Live and batch scoring share one code path** (`DeviceMonitor`), and a test checks they agree, so the dashboard and the evaluation cannot drift apart.
- **CUSUM cap and asymmetric smoothing** came from watching the demo. An uncapped CUSUM kept devices flagged for ~60 ticks after an attack ended, and a symmetric average let borderline devices flicker (alert onsets fell from 81 to 65 against 44 real attacks).

## Limitations

- Everything is simulated. The simulator's attacks are simple, so a real deployment would need real traffic and much harder negatives.
- Each device's baseline assumes its first 200 ticks are clean.
- 8 of 61 harmless sync bursts trigger an alert, and alerts can re-fire briefly while a device recovers.
- SHAP explains what the *model* relied on, not the ground truth. Correlated signals share credit, so a port scan may be explained by packet rate as well as destination count.
- `sensor_spoof` takes ~19 ticks to catch, because KL-divergence needs a window's worth of evidence.

## Project layout

```
mediot_shield/
  simulator.py     fleet simulator, live stream, attack injection
  detectors.py     DeviceMonitor (baseline, CUSUM, KL) and Isolation Forest wrapper
  features.py      replays telemetry through the monitors for training and evaluation
  trust.py         XGBoost fusion, training, save/load
  explain.py       SHAP explanations
  pipeline.py      live FleetMonitor and batch scoring
  evaluate.py      held-out metrics and ablation
  cli.py           the `mediot` command
  dashboard/app.py Streamlit dashboard
  config.py        every tunable in one place
tests/             23 tests: simulator, detectors, live-vs-batch agreement, explanations
```

Run the tests with `pytest`.
