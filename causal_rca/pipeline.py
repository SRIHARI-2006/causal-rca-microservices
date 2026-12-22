from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

METRICS = ["cpu", "memory", "latency", "error_rate"]


def _get_services(metrics_df: pd.DataFrame, services: Optional[List[str]] = None) -> List[str]:
    if services is not None:
        return list(services)
    return sorted(metrics_df["service"].unique().tolist())


def detect_anomalies(
    metrics_df: pd.DataFrame,
    z_threshold: float = 4.5,
    min_consecutive: int = 2,
    services: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Optional[pd.Timestamp]]]:
    """Detect anomalies using Robust Z-score: (x - median) / (IQR + 1e-6).

    Returns:
      anomaly_scores: DataFrame indexed by timestamp with one column per service.
      t_onset: dict mapping each service to its first sustained anomaly timestamp (or None).
    """
    svc_list = _get_services(metrics_df, services)
    timestamps = pd.Index(sorted(metrics_df["timestamp"].unique()), name="timestamp")
    score_cols: Dict[str, np.ndarray] = {}
    t_onset: Dict[str, Optional[pd.Timestamp]] = {}

    for svc in svc_list:
        sub = (
            metrics_df[metrics_df["service"] == svc]
            .sort_values("timestamp")
            .set_index("timestamp")[METRICS]
        )
        sub = sub.reindex(timestamps).interpolate().bfill().ffill()

        z_mat = []
        for col in METRICS:
            vals = sub[col].to_numpy(dtype=float)
            med = np.median(vals)
            q75, q25 = np.percentile(vals, [75, 25])
            iqr = q75 - q25
            z = np.maximum(0.0, (vals - med) / (iqr + 1e-6))
            z_mat.append(z)

        z_stack = np.vstack(z_mat)  # (4, T)
        # Combine max and mean so single-metric leaks and multi-metric spikes both register cleanly.
        svc_score = 0.6 * np.max(z_stack, axis=0) + 0.4 * np.mean(z_stack, axis=0)
        score_cols[svc] = svc_score

        above = svc_score >= z_threshold
        onset: Optional[pd.Timestamp] = None
        run = 0
        for idx, flag in enumerate(above):
            if flag:
                run += 1
                if run >= min_consecutive:
                    onset = timestamps[idx - min_consecutive + 1]
                    break
            else:
                run = 0
        t_onset[svc] = onset

    anomaly_scores = pd.DataFrame(score_cols, index=timestamps)
    return anomaly_scores, t_onset


def build_topology_mask(
    services: List[str],
    call_edges: List[Tuple[str, str]],
) -> np.ndarray:
    """Build symmetric binary N x N adjacency mask M with zero diagonal."""
    n = len(services)
    idx = {s: i for i, s in enumerate(services)}
    mask = np.zeros((n, n), dtype=np.float32)
    for src, dst in call_edges:
        if src in idx and dst in idx and src != dst:
            i, j = idx[src], idx[dst]
            mask[i, j] = 1.0
            mask[j, i] = 1.0
    np.fill_diagonal(mask, 0.0)
    return mask


class _MaskedNeuralGranger(nn.Module):
    """Lightweight masked Neural Granger lagged predictor (CPU-friendly)."""

    def __init__(self, n_services: int, max_lag: int, eff_mask: torch.Tensor):
        super().__init__()
        self.n_services = n_services
        self.max_lag = max_lag
        self.register_buffer("eff_mask", eff_mask)
        # Cross-service lagged weights: raw_cross[lag, u, v] => influence of u(t-lag-1) on v(t)
        self.raw_cross = nn.Parameter(torch.full((max_lag, n_services, n_services), -2.5))
        # Autoregressive self-lag weights prevent inertia from leaking into cross-service edges.
        self.raw_self = nn.Parameter(torch.full((max_lag, n_services), -1.0))
        self.bias = nn.Parameter(torch.zeros(n_services))

    def cross_weights(self) -> torch.Tensor:
        return F.softplus(self.raw_cross) * self.eff_mask.unsqueeze(0)

    def forward(self, lagged_inputs: torch.Tensor) -> torch.Tensor:
        # lagged_inputs: (B, max_lag, N) ordered from lag=1 to max_lag
        w_cross = self.cross_weights()  # (L, N, N)
        w_self = torch.sigmoid(self.raw_self)  # (L, N)
        cross_term = torch.einsum("bln,lnm->bm", lagged_inputs, w_cross)
        self_term = (lagged_inputs * w_self.unsqueeze(0)).sum(dim=1)
        return cross_term + self_term + self.bias


def _enforce_dag(A: np.ndarray, services: List[str]) -> np.ndarray:
    """Break any cycles by iteratively removing the weakest edge inside a cycle."""
    n = len(services)
    mat = A.copy()
    np.fill_diagonal(mat, 0.0)
    # First resolve direct 2-cycles by keeping the stronger direction.
    for i in range(n):
        for j in range(i + 1, n):
            if mat[i, j] > 0.0 and mat[j, i] > 0.0:
                if mat[i, j] >= mat[j, i]:
                    mat[j, i] = 0.0
                else:
                    mat[i, j] = 0.0

    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if mat[i, j] > 0.0:
                G.add_edge(i, j, weight=float(mat[i, j]))

    while not nx.is_directed_acyclic_graph(G):
        cycle = next(nx.simple_cycles(G))
        edges_in_cycle = [(cycle[k], cycle[(k + 1) % len(cycle)]) for k in range(len(cycle))]
        weakest = min(edges_in_cycle, key=lambda e: G[e[0]][e[1]]["weight"])
        G.remove_edge(*weakest)
        mat[weakest[0], weakest[1]] = 0.0

    return mat


def build_causal_graph(
    metrics_df: pd.DataFrame,
    mask: np.ndarray,
    t_onset: Dict[str, Optional[pd.Timestamp]],
    services: Optional[List[str]] = None,
    max_lag: int = 5,
    epochs: int = 240,
    lr: float = 0.06,
    l1_reg: float = 0.025,
    prune_threshold: float = 0.08,
    use_mask: bool = True,
    use_temporal: bool = True,
    seed: int = 42,
) -> np.ndarray:
    """Combine topology mask M, temporal precedence (t_onset[u] <= t_onset[v]),
    and PyTorch masked Neural Granger weights to output weighted causal DAG A* (N x N).

    Convention: A*[u, v] > 0 indicates causal influence FROM u TO v.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    svc_list = _get_services(metrics_df, services)
    n = len(svc_list)
    anomaly_df, _ = detect_anomalies(metrics_df, services=svc_list)
    X = anomaly_df[svc_list].to_numpy(dtype=np.float32)

    # Effective constraint mask combines M and temporal precedence.
    eff_mask = mask.astype(np.float32).copy() if use_mask else np.ones((n, n), dtype=np.float32)
    np.fill_diagonal(eff_mask, 0.0)

    if use_temporal:
        t_mask = np.zeros((n, n), dtype=np.float32)
        for i, u in enumerate(svc_list):
            tu = t_onset.get(u)
            if tu is None:
                continue
            for j, v in enumerate(svc_list):
                if i == j:
                    continue
                tv = t_onset.get(v)
                if tv is not None and tu <= tv:
                    t_mask[i, j] = 1.0
        eff_mask = eff_mask * t_mask

    if eff_mask.sum() == 0:
        return np.zeros((n, n), dtype=np.float64)

    # Prepare lagged training tensors from the anomaly trajectory.
    scale = np.maximum(X.max(axis=0, keepdims=True), 1.0)
    X_norm = X / scale
    t_len = X_norm.shape[0]
    inputs_list = []
    targets_list = []
    for t in range(max_lag, t_len):
        lags = [X_norm[t - l] for l in range(1, max_lag + 1)]
        inputs_list.append(np.stack(lags, axis=0))
        targets_list.append(X_norm[t])

    lagged_x = torch.tensor(np.stack(inputs_list, axis=0), dtype=torch.float32)
    target_y = torch.tensor(np.stack(targets_list, axis=0), dtype=torch.float32)

    model = _MaskedNeuralGranger(n, max_lag, torch.tensor(eff_mask, dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = model(lagged_x)
        mse = F.mse_loss(pred, target_y)
        l1 = model.cross_weights().mean()
        loss = mse + l1_reg * l1
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        w_sum = model.cross_weights().sum(dim=0).cpu().numpy().astype(np.float64)

    # Keep only active masked entries above pruning threshold.
    w_sum = w_sum * eff_mask
    w_max = float(w_sum.max()) if w_sum.size else 0.0
    if w_max > 0.0:
        abs_thresh = max(prune_threshold, 0.12 * w_max)
        w_sum[w_sum < abs_thresh] = 0.0

    # Keep DAG acyclic and well-conditioned for forward replay.
    A_star = _enforce_dag(w_sum, svc_list)
    return A_star
