"""Live telemetry simulator for a small fleet of medical IoT devices.

Each device emits five signals per tick: three network signals (outbound bytes,
outbound packets, distinct destinations), one device-specific sensor reading and
the response latency.  Devices behave normally until a scenario starts:

    exfiltration  sudden jump in outbound traffic to more destinations
    slow_leak     outbound traffic creeps upward over a long period
    sensor_spoof  sensor readings flatline and shift (replayed or forged data)
    port_scan     many new destinations contacted with tiny packets
    benign_sync   harmless short traffic burst (a hard negative, label 0)

Every record carries a ground-truth ``label`` (1 while the device is behaving
maliciously) and a ``scenario`` name, which is what the XGBoost stage trains on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd

from . import config as cfg

ATTACKS = ("exfiltration", "slow_leak", "sensor_spoof", "port_scan")
BENIGN = "benign_sync"
ATTACK_WEIGHTS = (0.30, 0.15, 0.20, 0.35)  # order matches ATTACKS; long scenarios are picked less often
AR_PHI = 0.3  # lag-1 autocorrelation of the noise, so readings are not pure white noise


@dataclass(frozen=True)
class DeviceProfile:
    prefix: str
    device_type: str
    reading_name: str
    reading_unit: str
    bytes_kbps: tuple[float, float]   # mean, sd of outbound KB/s
    pkt_bytes: float                  # typical packet size in bytes
    dest_mean: float                  # typical distinct destinations per tick
    reading: tuple[float, float]      # mean, sd of the sensor reading
    latency: tuple[float, float]      # mean, sd of response latency in ms


PROFILES = [
    DeviceProfile("PM", "Patient monitor", "heart rate", "bpm", (42, 4), 700, 3, (74, 3.5), (38, 5)),
    DeviceProfile("IP", "Infusion pump", "flow rate", "ml/h", (9, 1.2), 400, 2, (25, 0.6), (55, 7)),
    DeviceProfile("VT", "Ventilator", "respiratory rate", "breaths/min", (20, 2.5), 500, 2, (15, 0.9), (42, 5)),
    DeviceProfile("PO", "Pulse oximeter", "SpO2", "%", (6, 0.9), 300, 2, (97, 0.6), (30, 4)),
    DeviceProfile("GS", "Glucose sensor", "glucose", "mg/dL", (3, 0.5), 250, 1, (108, 5), (65, 9)),
    DeviceProfile("IG", "Imaging gateway", "queue depth", "jobs", (160, 15), 1200, 4, (12, 2.5), (80, 10)),
]


@dataclass
class Effect:
    """How an active scenario bends the normal signals on this tick."""
    bytes_mult: float = 1.0
    pkt_size_mult: float = 1.0
    dest_add: float = 0.0
    latency_mult: float = 1.0
    reading_sd_mult: float = 1.0
    reading_shift_sd: float = 0.0   # shift of the reading mean, in baseline standard deviations
    label: int = 0


@dataclass
class ActiveScenario:
    name: str
    duration: int
    params: dict = field(default_factory=dict)
    t: int = 0

    def effect(self) -> Effect:
        n, p = self.name, self.params
        progress = (self.t + 1) / self.duration
        if n == "exfiltration":
            k = min(1.0, (self.t + 1) / 3)
            return Effect(bytes_mult=1 + (p["mult"] - 1) * k, pkt_size_mult=1 + 0.4 * k,
                          dest_add=3 * k, latency_mult=1 + 0.25 * k, label=1)
        if n == "slow_leak":
            # Labelled malicious once the drift is measurable, not from its very first tick.
            return Effect(bytes_mult=1 + (p["mult"] - 1) * progress,
                          dest_add=1.0 if progress > 0.5 else 0.0,
                          latency_mult=1 + 0.1 * progress, label=int(progress >= 0.3))
        if n == "sensor_spoof":
            k = min(1.0, (self.t + 1) / 5)
            return Effect(reading_sd_mult=1 - 0.85 * k, reading_shift_sd=1.2 * k, label=1)
        if n == "port_scan":
            k = min(1.0, (self.t + 1) / 2)
            return Effect(bytes_mult=1 + 0.15 * k, pkt_size_mult=1 - 0.65 * k,
                          dest_add=p["dest_add"] * k, latency_mult=1 + 0.15 * k, label=1)
        if n == BENIGN:
            return Effect(bytes_mult=1.7, pkt_size_mult=1.1, dest_add=1.0, label=0)
        raise ValueError(f"unknown scenario: {n}")


def _new_scenario(name: str, rng: np.random.Generator, duration: int | None = None) -> ActiveScenario:
    if name == "exfiltration":
        return ActiveScenario(name, duration or int(rng.integers(40, 81)), {"mult": rng.uniform(3, 5)})
    if name == "slow_leak":
        return ActiveScenario(name, duration or int(rng.integers(100, 161)), {"mult": rng.uniform(1.5, 1.9)})
    if name == "sensor_spoof":
        return ActiveScenario(name, duration or int(rng.integers(60, 121)))
    if name == "port_scan":
        return ActiveScenario(name, duration or int(rng.integers(25, 51)), {"dest_add": rng.uniform(12, 30)})
    if name == BENIGN:
        return ActiveScenario(name, duration or int(rng.integers(8, 16)))
    raise ValueError(f"unknown scenario: {name}. Choose from {ATTACKS + (BENIGN,)}")


class SimulatedDevice:
    def __init__(self, device_id: str, profile: DeviceProfile, rng: np.random.Generator,
                 attack_rate: float, benign_rate: float):
        self.id = device_id
        self.profile = profile
        self.rng = rng
        self.attack_rate = attack_rate
        self.benign_rate = benign_rate
        level = rng.uniform(0.9, 1.1)  # every device sits at a slightly different operating level
        self.bytes_mean = profile.bytes_kbps[0] * level
        self.bytes_sd = profile.bytes_kbps[1] * level
        self.reading_mean = profile.reading[0] * rng.uniform(0.97, 1.03)
        self.latency_mean = profile.latency[0] * rng.uniform(0.9, 1.1)
        self._noise = rng.standard_normal(4)
        self.scenario: ActiveScenario | None = None
        self.cooldown = 0
        self.tick = 0
        self.episode = 0       # counter of scenarios seen so far on this device
        self.episode_id = 0    # id of the currently active scenario (0 = none)

    def start(self, name: str, duration: int | None = None) -> None:
        self.scenario = _new_scenario(name, self.rng, duration)
        self.episode += 1
        self.episode_id = self.episode

    def _maybe_start(self) -> None:
        if self.scenario is not None:
            return
        if self.cooldown > 0:
            self.cooldown -= 1
            return
        if self.tick < cfg.ATTACK_EARLIEST:
            return
        r = self.rng.random()
        if r < self.attack_rate:
            self.start(str(self.rng.choice(ATTACKS, p=ATTACK_WEIGHTS)))
        elif r < self.attack_rate + self.benign_rate:
            self.start(BENIGN)

    def step(self) -> dict:
        self._maybe_start()
        eff = self.scenario.effect() if self.scenario else Effect()
        name = self.scenario.name if self.scenario else ""
        episode = self.episode_id if self.scenario else 0

        self._noise = AR_PHI * self._noise + np.sqrt(1 - AR_PHI ** 2) * self.rng.standard_normal(4)
        e = self._noise
        p = self.profile

        kbps = max(0.1, (self.bytes_mean + self.bytes_sd * e[0]) * eff.bytes_mult)
        pkt_size = p.pkt_bytes * eff.pkt_size_mult * (1 + 0.04 * e[1])
        packets = kbps * 1024 / max(pkt_size, 20.0)
        dests = max(1, int(self.rng.poisson(p.dest_mean + eff.dest_add)))
        reading = self.reading_mean + p.reading[1] * (eff.reading_sd_mult * e[2] + eff.reading_shift_sd)
        latency = max(5.0, (self.latency_mean + p.latency[1] * e[3]) * eff.latency_mult)

        record = {
            "tick": self.tick,
            "device_id": self.id,
            "device_type": p.device_type,
            "bytes_out": round(kbps, 3),
            "packets_out": round(packets, 3),
            "dest_count": dests,
            "reading": round(reading, 3),
            "latency_ms": round(latency, 3),
            "label": eff.label,
            "scenario": name,
            "episode": episode,
        }

        if self.scenario is not None:
            self.scenario.t += 1
            if self.scenario.t >= self.scenario.duration:
                self.scenario = None
                self.episode_id = 0
                self.cooldown = cfg.COOLDOWN_TICKS
        self.tick += 1
        return record


class FleetSimulator:
    """A fleet of simulated devices that produces one telemetry record per device per tick."""

    def __init__(self, n_devices: int = 6, seed: int = 0,
                 attack_rate: float = cfg.ATTACK_RATE, benign_rate: float = cfg.BENIGN_RATE):
        self.seed = seed
        self.tick = 0
        self.devices: list[SimulatedDevice] = []
        for i in range(n_devices):
            profile = PROFILES[i % len(PROFILES)]
            rng = np.random.default_rng([seed, i])
            self.devices.append(SimulatedDevice(f"{profile.prefix}-{i + 1:02d}", profile, rng,
                                                attack_rate, benign_rate))

    @property
    def device_info(self) -> dict[str, DeviceProfile]:
        return {d.id: d.profile for d in self.devices}

    def step(self) -> list[dict]:
        records = [d.step() for d in self.devices]
        self.tick += 1
        return records

    def inject(self, device_id: str, scenario: str, duration: int | None = None) -> None:
        """Force a scenario onto a device right now (used by the CLI and the dashboard)."""
        for d in self.devices:
            if d.id == device_id:
                d.start(scenario, duration)
                return
        raise KeyError(f"no such device: {device_id}")

    def stream(self, n_ticks: int | None = None, delay: float = 0.0) -> Iterator[list[dict]]:
        """Yield one list of records per tick, optionally sleeping to mimic real time."""
        count = 0
        while n_ticks is None or count < n_ticks:
            yield self.step()
            count += 1
            if delay > 0:
                time.sleep(delay)

    def run(self, n_ticks: int) -> pd.DataFrame:
        rows = [rec for tick_records in self.stream(n_ticks) for rec in tick_records]
        return pd.DataFrame(rows)
