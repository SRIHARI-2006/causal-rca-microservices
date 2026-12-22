from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SERVICES: List[str] = ["API_Gateway", "Order", "Payment", "Database", "Auth"]
CALL_EDGES: List[Tuple[str, str]] = [
    ("API_Gateway", "Order"),
    ("Order", "Payment"),
    ("Payment", "Database"),
]
METRICS: List[str] = ["cpu", "memory", "latency", "error_rate"]
REQUIRED_COLUMNS: List[str] = ["timestamp", "service"] + METRICS

SCENARIOS: List[Dict[str, object]] = [
    {
        "name": "Database Overload",
        "root": "Database",
        "path": ["Database", "Payment", "Order", "API_Gateway"],
        "seed": 101,
    },
    {
        "name": "Payment Latency Spike",
        "root": "Payment",
        "path": ["Payment", "Order", "API_Gateway"],
        "seed": 202,
    },
    {
        "name": "Order Memory Leak",
        "root": "Order",
        "path": ["Order", "API_Gateway"],
        "seed": 303,
    },
]


def _baseline_metrics(rng: np.random.Generator, n_steps: int, service: str) -> Dict[str, np.ndarray]:
    base_profiles = {
        "API_Gateway": {"cpu": 28.0, "memory": 42.0, "latency": 35.0, "error_rate": 0.4},
        "Order": {"cpu": 32.0, "memory": 48.0, "latency": 28.0, "error_rate": 0.3},
        "Payment": {"cpu": 26.0, "memory": 40.0, "latency": 24.0, "error_rate": 0.2},
        "Database": {"cpu": 35.0, "memory": 55.0, "latency": 12.0, "error_rate": 0.1},
        "Auth": {"cpu": 22.0, "memory": 38.0, "latency": 18.0, "error_rate": 0.2},
    }
    noise_scales = {"cpu": 1.2, "memory": 0.9, "latency": 1.1, "error_rate": 0.05}
    prof = base_profiles[service]
    t = np.arange(n_steps, dtype=float)
    seasonal = np.sin(2.0 * np.pi * t / 60.0)
    data = {}
    for m in METRICS:
        arr = prof[m] + 0.6 * seasonal * noise_scales[m] + rng.normal(0.0, noise_scales[m], n_steps)
        data[m] = np.clip(arr, 0.01, None)
    return data


def _smooth_step(n_steps: int, start: int, ramp: int = 3) -> np.ndarray:
    x = np.zeros(n_steps, dtype=float)
    for i in range(start, n_steps):
        x[i] = min(1.0, (i - start + 1) / max(1, ramp))
    return x


def _simulate_auth_distractor(rng: np.random.Generator, auth: Dict[str, np.ndarray], n_steps: int, start: int) -> None:
    """Inject an unrelated Auth spike to test false-positive rejection."""
    pulse = np.zeros(n_steps, dtype=float)
    end = min(n_steps, start + 12)
    pulse[start:end] = 1.0
    auth["cpu"] += 34.0 * pulse + rng.normal(0.0, 0.4, n_steps) * pulse
    auth["memory"] += 16.0 * pulse
    auth["latency"] += 26.0 * pulse
    auth["error_rate"] += 2.6 * pulse


def simulate_scenario(
    scenario: str = "Database Overload",
    n_steps: int = 160,
    freq_seconds: int = 5,
    seed: int = 42,
) -> Tuple[pd.DataFrame, List[Tuple[str, str]], str, List[str]]:
    """Simulate a staggered microservice fault scenario over regular 5s timestamps.

    Faults occupy <25% of the timeline so median/IQR remain uncontaminated by anomalies.
    Returns (metrics_df, call_edges, ground_truth_root, ground_truth_path).
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01 00:00:00", periods=n_steps, freq=f"{freq_seconds}s")
    series = {svc: _baseline_metrics(rng, n_steps, svc) for svc in SERVICES}

    # Onset starts at step 122..131 (<24% of 160 steps) so robust IQR stays clean.
    t0 = int(n_steps * 0.7625)  # 122 for n_steps=160
    lag = 3

    key = scenario.strip().lower()
    if "database" in key:
        ground_truth_root = "Database"
        ground_truth_path = ["Database", "Payment", "Order", "API_Gateway"]

        # Unrelated Auth distractor starts slightly after Database (loud isolated spike).
        _simulate_auth_distractor(rng, series["Auth"], n_steps, start=t0 + 1)

        db_sig = _smooth_step(n_steps, t0, ramp=2) * (1.0 + 0.08 * np.sin(np.arange(n_steps) * 0.5))
        series["Database"]["cpu"] += 52.0 * db_sig
        series["Database"]["memory"] += 28.0 * db_sig
        series["Database"]["latency"] += 85.0 * db_sig
        series["Database"]["error_rate"] += 6.5 * db_sig

        # Lagged propagation: Database -> Payment -> Order -> API_Gateway
        for hop, svc in enumerate(["Payment", "Order", "API_Gateway"], start=1):
            decay = 0.88 ** hop
            shifted = np.zeros(n_steps, dtype=float)
            shift = hop * lag
            shifted[shift:] = db_sig[:-shift]
            series[svc]["cpu"] += 22.0 * decay * shifted
            series[svc]["memory"] += 10.0 * decay * shifted
            series[svc]["latency"] += 95.0 * decay * shifted
            series[svc]["error_rate"] += 7.5 * decay * shifted

    elif "payment" in key:
        ground_truth_root = "Payment"
        ground_truth_path = ["Payment", "Order", "API_Gateway"]

        # Auth distractor starts around the same window to challenge non-topology baselines.
        _simulate_auth_distractor(rng, series["Auth"], n_steps, start=t0)

        pay_sig = _smooth_step(n_steps, t0, ramp=2) * (1.0 + 0.1 * np.cos(np.arange(n_steps) * 0.45))
        series["Payment"]["cpu"] += 30.0 * pay_sig
        series["Payment"]["memory"] += 14.0 * pay_sig
        series["Payment"]["latency"] += 130.0 * pay_sig
        series["Payment"]["error_rate"] += 8.2 * pay_sig

        # Database stays healthy except tiny backpressure noise.
        series["Database"]["cpu"] += rng.normal(0.0, 0.3, n_steps)

        for hop, svc in enumerate(["Order", "API_Gateway"], start=1):
            decay = 0.90 ** hop
            shifted = np.zeros(n_steps, dtype=float)
            shift = hop * lag
            shifted[shift:] = pay_sig[:-shift]
            series[svc]["cpu"] += 18.0 * decay * shifted
            series[svc]["memory"] += 8.0 * decay * shifted
            series[svc]["latency"] += 120.0 * decay * shifted
            series[svc]["error_rate"] += 8.8 * decay * shifted

    elif "order" in key:
        ground_truth_root = "Order"
        ground_truth_path = ["Order", "API_Gateway"]

        # Auth distractor spike to test false-positive rejection.
        _simulate_auth_distractor(rng, series["Auth"], n_steps, start=t0 + 2)

        # Memory leak ramp inside Order followed by GC-induced latency/error rise.
        order_mem = np.zeros(n_steps, dtype=float)
        ramp_len = max(1, n_steps - t0)
        order_mem[t0:] = np.linspace(0.35, 1.0, ramp_len)
        series["Order"]["memory"] += 44.0 * order_mem
        series["Order"]["cpu"] += 32.0 * order_mem
        series["Order"]["latency"] += 70.0 * order_mem
        series["Order"]["error_rate"] += 5.5 * order_mem

        gw_sig = np.zeros(n_steps, dtype=float)
        gw_sig[lag:] = order_mem[:-lag]
        series["API_Gateway"]["memory"] += 10.0 * gw_sig
        series["API_Gateway"]["cpu"] += 20.0 * gw_sig
        series["API_Gateway"]["latency"] += 76.0 * gw_sig
        series["API_Gateway"]["error_rate"] += 6.2 * gw_sig
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    rows = []
    for svc in SERVICES:
        svc_data = series[svc]
        for i in range(n_steps):
            rows.append(
                {
                    "timestamp": timestamps[i],
                    "service": svc,
                    "cpu": float(np.clip(svc_data["cpu"][i], 0.0, 100.0)),
                    "memory": float(np.clip(svc_data["memory"][i], 0.0, 100.0)),
                    "latency": float(np.clip(svc_data["latency"][i], 0.1, None)),
                    "error_rate": float(np.clip(svc_data["error_rate"][i], 0.0, 100.0)),
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values(["timestamp", "service"]).reset_index(drop=True)
    return metrics_df, list(CALL_EDGES), ground_truth_root, ground_truth_path


def load_csv(path: str) -> pd.DataFrame:
    """Stub loader for plugging in MultiDimension-Localization or real telemetry CSVs.

    Expected columns: timestamp, service, cpu, memory, latency, error_rate.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Telemetry CSV not found: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["timestamp", "service"]).reset_index(drop=True)
