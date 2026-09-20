"""Command line interface: ``mediot simulate | train | run | evaluate | dashboard``."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import config as cfg
from .simulator import ATTACKS, BENIGN, FleetSimulator

SCENARIOS = ATTACKS + (BENIGN,)
COLORS = {"Trusted": "32", "Watch": "33", "Suspicious": "38;5;208", "Critical": "31"}


def _paint(text: str, severity: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{COLORS.get(severity, '0')}m{text}\033[0m"


def _parse_injection(spec: str) -> tuple[int, str, str]:
    """Parse ``DEVICE:scenario@tick`` such as ``PM-01:exfiltration@300``."""
    try:
        head, tick = spec.rsplit("@", 1)
        device, scenario = head.split(":", 1)
        tick_i = int(tick)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{spec}' is not DEVICE:scenario@tick, e.g. PM-01:exfiltration@300")
    if scenario not in SCENARIOS:
        raise argparse.ArgumentTypeError(f"unknown scenario '{scenario}'. Choose from: {', '.join(SCENARIOS)}")
    return tick_i, device, scenario


# ---------------------------------------------------------------------------
def cmd_simulate(args: argparse.Namespace) -> None:
    df = FleetSimulator(args.devices, seed=args.seed).run(args.ticks)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} records ({args.devices} devices x {args.ticks} ticks) to {args.out}")
    print(f"Malicious ticks: {df['label'].mean():.1%}. Scenarios: "
          + ", ".join(f"{k}={v}" for k, v in df[df.scenario != ''].groupby('scenario').size().items()))


def cmd_train(args: argparse.Namespace) -> None:
    from .trust import train_engine
    engine = train_engine(n_if_runs=args.if_runs, n_xgb_runs=args.xgb_runs, ticks=args.ticks,
                          n_devices=args.devices, seed=args.seed)
    print(f"Saved model to {engine.save(args.model_dir)}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .evaluate import evaluate, format_report
    from .trust import load_or_train
    engine = load_or_train(args.model_dir)
    print(format_report(evaluate(engine, seed=args.seed, ticks=args.ticks, n_devices=args.devices)))


def cmd_run(args: argparse.Namespace) -> None:
    from .pipeline import FleetMonitor
    from .trust import load_or_train

    engine = load_or_train(args.model_dir)
    sim = (FleetSimulator(args.devices, seed=args.seed, attack_rate=0.0, benign_rate=0.0)
           if args.scripted else FleetSimulator(args.devices, seed=args.seed))
    monitor = FleetMonitor(engine)
    plan: dict[int, list[tuple[str, str]]] = {}
    for tick, device, scenario in args.inject or []:
        if device not in sim.device_info:
            sys.exit(f"Unknown device '{device}'. This fleet has: {', '.join(sim.device_info)}")
        plan.setdefault(tick, []).append((device, scenario))

    print(f"Streaming {args.devices} simulated devices for {args.ticks} ticks "
          f"(first {cfg.CALIBRATION_TICKS} ticks are calibration).")
    last_severity: dict[str, str] = {}
    alerts = 0
    for records in sim.stream(args.ticks, delay=args.delay):
        tick = records[0]["tick"]
        for device, scenario in plan.get(tick, []):
            sim.inject(device, scenario)
            print(f"[t={tick:>4}] >>> injected {scenario} on {device}")
        statuses = monitor.process_tick(records)
        if tick == cfg.CALIBRATION_TICKS:
            print(f"[t={tick:>4}] calibration complete, scoring started")
        for st in statuses:
            if st.calibrating:
                continue
            if st.severity != last_severity.get(st.device_id, "Trusted"):
                if st.severity in ("Suspicious", "Critical") and last_severity.get(st.device_id) not in ("Suspicious", "Critical"):
                    alerts += 1
                label = _paint(f"{st.severity.upper():<10}", st.severity)
                print(f"[t={tick:>4}] {st.device_id}  trust {st.trust:5.1f}  {label} {st.explanation}")
            last_severity[st.device_id] = st.severity
        if args.table_every and tick > cfg.CALIBRATION_TICKS and tick % args.table_every == 0:
            print(f"--- fleet at t={tick} " + "-" * 40)
            for st in statuses:
                print(f"  {st.device_id}  trust {st.trust:5.1f}  " + _paint(f"{st.severity:<10}", st.severity))
    print(f"Done. {alerts} device(s) crossed into Suspicious or Critical during the run.")


def cmd_dashboard(args: argparse.Namespace) -> None:
    app = Path(__file__).parent / "dashboard" / "app.py"
    env = dict(os.environ, MEDIOT_MODEL_DIR=str(args.model_dir))
    cmd = [sys.executable, "-m", "streamlit", "run", str(app), "--server.port", str(args.port),
           "--browser.gatherUsageStats", "false", "--theme.base", "light",
           "--theme.primaryColor", "#1E7F74", "--theme.backgroundColor", "#F4F6F5",
           "--theme.secondaryBackgroundColor", "#E7ECEB", "--theme.textColor", "#14232B"]
    try:
        raise SystemExit(subprocess.call(cmd, env=env))
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mediot", description="MedIoT Shield (mini): trust scores for simulated medical IoT devices.")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, seed: int) -> None:
        p.add_argument("--devices", type=int, default=6, help="number of simulated devices (default 6)")
        p.add_argument("--seed", type=int, default=seed, help=f"random seed (default {seed})")

    p = sub.add_parser("simulate", help="generate labelled telemetry and save it as CSV")
    common(p, 1)
    p.add_argument("--ticks", type=int, default=1500)
    p.add_argument("--out", default="telemetry.csv")
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("train", help="train Isolation Forest + XGBoost on simulated data")
    common(p, 0)
    p.add_argument("--ticks", type=int, default=1500, help="ticks per training run")
    p.add_argument("--if-runs", type=int, default=4, help="simulated runs used for Isolation Forest")
    p.add_argument("--xgb-runs", type=int, default=8, help="simulated runs used for XGBoost")
    p.add_argument("--model-dir", default=str(cfg.DEFAULT_MODEL_DIR))
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("run", help="stream live simulated telemetry and print trust events")
    common(p, 7)
    p.add_argument("--ticks", type=int, default=700)
    p.add_argument("--delay", type=float, default=0.02, help="seconds between ticks (1.0 = real time)")
    p.add_argument("--table-every", type=int, default=100, help="print a fleet table every N ticks (0 = never)")
    p.add_argument("--inject", type=_parse_injection, action="append", metavar="DEVICE:SCENARIO@TICK",
                   help=f"force a scenario, e.g. PM-01:exfiltration@300 ({', '.join(SCENARIOS)})")
    p.add_argument("--scripted", action="store_true",
                   help="no random attacks: only the ones given with --inject happen")
    p.add_argument("--model-dir", default=str(cfg.DEFAULT_MODEL_DIR))
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("evaluate", help="score a held-out simulation and print metrics")
    common(p, 9000)
    p.add_argument("--ticks", type=int, default=3000)
    p.add_argument("--model-dir", default=str(cfg.DEFAULT_MODEL_DIR))
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("dashboard", help="open the Streamlit dashboard")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--model-dir", default=str(cfg.DEFAULT_MODEL_DIR))
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
