"""Evaluate the trust pipeline on a fresh, held-out simulation.

Reported numbers come from *synthetic* telemetry with injected attacks, so they show that
the pipeline works as designed, not how it would perform on real hospital networks.
Ticks that are ambiguous (the quiet start of a slow leak and the recovery period after any
attack) are excluded from tick-level metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from . import config as cfg
from .features import CUSUM_NAMES, KL_NAMES, ambiguous_mask
from .pipeline import score_dataframe
from .simulator import ATTACKS, BENIGN, FleetSimulator
from .trust import TrustEngine

HELD_OUT_SEED = 9000  # never used by training (training seeds are 0..11 and 1000..1007)


def evaluate(engine: TrustEngine, seed: int = HELD_OUT_SEED, ticks: int = 3000,
             n_devices: int = 6) -> dict:
    df = FleetSimulator(n_devices, seed=seed).run(ticks)
    scored = score_dataframe(engine, df)
    scored["alert"] = scored["trust"] < cfg.ALERT_TRUST

    usable = scored[~ambiguous_mask(scored)]
    y = usable["label"].to_numpy()
    alert = usable["alert"].to_numpy()
    prec, rec, f1, _ = precision_recall_fscore_support(y, alert, average="binary", zero_division=0)
    fpr = float(alert[y == 0].mean()) if (y == 0).any() else 0.0

    # Ablation: threshold-free AUC of each detector on its own vs the fused trust score.
    ablation = {
        "Isolation Forest alone": roc_auc_score(y, usable["if_score"]),
        "KL-divergence alone (max over signals)": roc_auc_score(y, usable[KL_NAMES].max(axis=1)),
        "CUSUM alone (max over signals)": roc_auc_score(y, usable[CUSUM_NAMES].max(axis=1)),
        "Fused XGBoost (raw, same footing as above)": roc_auc_score(y, usable["p_raw"]),
        "Fused XGBoost trust score (smoothed)": roc_auc_score(y, 1 - usable["trust"] / 100),
    }

    # Per-attack detection: did trust drop below the alert level, and how fast?
    episodes = []
    for (device, episode), g in scored[scored["episode"] > 0].groupby(["device_id", "episode"]):
        name = g["scenario"].iloc[0]
        if name == BENIGN:
            episodes.append({"scenario": name, "detected": bool(g["alert"].any()), "delay": None})
            continue
        labelled = g[g["label"] == 1]
        if labelled.empty:
            continue
        first = labelled["tick"].min()
        hits = labelled[labelled["alert"]]
        episodes.append({"scenario": name, "detected": not hits.empty,
                         "delay": int(hits["tick"].min() - first) if not hits.empty else None})
    ep = pd.DataFrame(episodes)

    per_scenario = {}
    for name in ATTACKS:
        sub = ep[ep["scenario"] == name] if not ep.empty else ep
        if sub.empty:
            continue
        delays = sub["delay"].dropna()
        per_scenario[name] = {"episodes": int(len(sub)), "detected": int(sub["detected"].sum()),
                              "median_delay": float(delays.median()) if len(delays) else None}
    benign = ep[ep["scenario"] == BENIGN] if not ep.empty else ep

    return {
        "seed": seed, "ticks": ticks, "devices": n_devices,
        "scored_ticks": int(len(usable)), "malicious_share": float(y.mean()),
        "alert_threshold": cfg.ALERT_TRUST,
        "precision": float(prec), "recall": float(rec), "f1": float(f1), "false_alert_rate": fpr,
        "ablation_auc": {k: float(v) for k, v in ablation.items()},
        "per_scenario": per_scenario,
        "benign_bursts": int(len(benign)),
        "benign_flagged": int(benign["detected"].sum()) if len(benign) else 0,
    }


def format_report(m: dict) -> str:
    lines = [
        f"Held-out simulation: seed {m['seed']}, {m['devices']} devices, {m['ticks']} ticks "
        f"({m['scored_ticks']:,} scored ticks, {m['malicious_share']:.1%} malicious)",
        "",
        f"Alert rule: trust < {m['alert_threshold']}",
        f"  precision {m['precision']:.3f}   recall {m['recall']:.3f}   F1 {m['f1']:.3f}   "
        f"false-alert rate on clean ticks {m['false_alert_rate']:.1%}",
        "",
        "Does fusion help? (ROC-AUC, higher is better)",
    ]
    for name, auc in m["ablation_auc"].items():
        lines.append(f"  {name:<44} {auc:.3f}")
    lines += ["", "Attack detection (delay counted from the first malicious tick)"]
    for name, s in m["per_scenario"].items():
        delay = "n/a" if s["median_delay"] is None else f"{s['median_delay']:.0f} ticks"
        lines.append(f"  {name:<14} detected {s['detected']}/{s['episodes']}   median delay {delay}")
    lines.append(f"\nHarmless sync bursts flagged: {m['benign_flagged']}/{m['benign_bursts']}")
    lines.append("Note: synthetic data, so treat these numbers as a demo of the pipeline, not a benchmark.")
    return "\n".join(lines)
