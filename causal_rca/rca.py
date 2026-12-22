from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import nnls


def _anomaly_vector(
    anomaly_scores: Union[pd.DataFrame, pd.Series, Dict[str, float], np.ndarray],
    services: List[str],
) -> np.ndarray:
    """Summarize anomaly severity per service into a non-negative 1D vector."""
    if isinstance(anomaly_scores, pd.DataFrame):
        vals = anomaly_scores[services].to_numpy(dtype=np.float64)
        # Blend peak and upper-quantile mean to capture sustained faults and ramps cleanly.
        peak = np.max(vals, axis=0)
        q90 = np.quantile(vals, 0.90, axis=0)
        vec = 0.5 * peak + 0.5 * q90
    elif isinstance(anomaly_scores, pd.Series):
        vec = np.array([float(anomaly_scores.get(s, 0.0)) for s in services], dtype=np.float64)
    elif isinstance(anomaly_scores, dict):
        vec = np.array([float(anomaly_scores.get(s, 0.0)) for s in services], dtype=np.float64)
    else:
        vec = np.asarray(anomaly_scores, dtype=np.float64).reshape(-1)
    return np.maximum(vec, 0.0)


def rank_root_causes(
    A: np.ndarray,
    anomaly_scores: Union[pd.DataFrame, pd.Series, Dict[str, float], np.ndarray],
    services: List[str],
    alpha: float = 0.85,
) -> List[Tuple[str, float]]:
    """Weighted Personalized PageRank on the reversed causal graph (effect -> cause).

    A[u, v] > 0 means cause u influences effect v. Walking v -> u concentrates
    PageRank probability mass on upstream root causes weighted by anomaly severity.
    """
    n = len(services)
    sev = _anomaly_vector(anomaly_scores, services)
    if sev.sum() <= 0.0:
        sev = np.ones(n, dtype=np.float64)
    personalization = {services[i]: float(sev[i] / sev.sum()) for i in range(n)}

    G_rev = nx.DiGraph()
    G_rev.add_nodes_from(services)
    for i, u in enumerate(services):
        for j, v in enumerate(services):
            w = float(A[i, j])
            if i != j and w > 0.0:
                G_rev.add_edge(v, u, weight=w)

    scores = nx.pagerank(G_rev, alpha=alpha, personalization=personalization, weight="weight")
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [(s, float(sc)) for s, sc in ranked]


def _stabilize_propagation_matrix(A: np.ndarray, max_radius: float = 0.92) -> np.ndarray:
    """Scale A slightly if its spectral radius or max column sum would destabilize replay."""
    n = A.shape[0]
    mat = np.maximum(A.astype(np.float64).copy(), 0.0)
    np.fill_diagonal(mat, 0.0)
    if mat.sum() == 0.0:
        return mat

    # Normalize strong incoming fan-in smoothly so forward propagation stays well-behaved.
    col_sums = mat.sum(axis=0)
    max_col = float(col_sums.max())
    if max_col > max_radius:
        mat = mat * (max_radius / max_col)

    eigs = np.abs(np.linalg.eigvals(mat))
    rho = float(eigs.max()) if eigs.size else 0.0
    if rho >= max_radius:
        mat = mat * (max_radius / rho)
    return mat


def _calibrate_structural_matrix(
    A: np.ndarray,
    anomaly_scores: Union[pd.DataFrame, pd.Series, Dict[str, float], np.ndarray],
    services: List[str],
    max_gain: float = 0.96,
) -> np.ndarray:
    """Calibrate steady-state propagation gains strictly along the learned DAG support (A > 0)."""
    n = A.shape[0]
    B = _stabilize_propagation_matrix(A, max_radius=max_gain)
    if not isinstance(anomaly_scores, pd.DataFrame) or B.sum() == 0.0:
        return B

    X = anomaly_scores[services].to_numpy(dtype=np.float64)
    if X.shape[0] < 5:
        return B

    B_cal = np.zeros_like(B)
    for v in range(n):
        parents = np.where(A[:, v] > 0.0)[0]
        if len(parents) == 0:
            continue
        # Weight each active parent by its learned causal edge strength prior via column scaling.
        prior = A[parents, v].astype(np.float64)
        prior_norm = prior / (prior.max() + 1e-8)
        X_pa = X[:, parents] * prior_norm[None, :]
        y_v = X[:, v]
        w_scaled, _ = nnls(X_pa, y_v)
        w = w_scaled * prior_norm
        w_sum = float(w.sum())
        if w_sum > max_gain:
            w = w * (max_gain / w_sum)
        B_cal[parents, v] = w

    return _stabilize_propagation_matrix(B_cal, max_radius=max_gain)


def counterfactual_replay(
    A: np.ndarray,
    anomaly_scores: Union[pd.DataFrame, pd.Series, Dict[str, float], np.ndarray],
    services: List[str],
    symptom: str = "API_Gateway",
    top_k: int = 2,
    suspects: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Counterfactual do-intervention replay for the top-2 root cause suspects.

    Under the linear SCM x = (I - B^T)^{-1} eps (with B supported strictly on A > 0),
    exogenous fault residuals are eps = max(0, (I - B^T) x). For each suspect s,
    set eps[s] = 0, propagate forward through B, and measure % error reduction at symptom.
    """
    if symptom not in services:
        raise ValueError(f"Symptom service '{symptom}' not in services: {services}")

    n = len(services)
    sym_idx = services.index(symptom)
    x = _anomaly_vector(anomaly_scores, services)
    B_eff = _calibrate_structural_matrix(A, anomaly_scores, services, max_gain=0.96)

    I = np.eye(n, dtype=np.float64)
    # Structural exogenous residual per service (unexplained by upstream parents in A).
    eps = np.maximum(0.0, (I - B_eff.T) @ x)
    # Propagator M_prop = (I - B_eff^T)^{-1} maps exogenous residuals to observed anomalies.
    M_prop = np.linalg.inv(I - B_eff.T)
    x_base = M_prop @ eps
    base_sym = float(x_base[sym_idx])

    ranked = rank_root_causes(A, anomaly_scores, services)
    # Exclude symptom itself from candidate root-cause suspects to avoid trivial tautology.
    ranked_non_symptom = [(s, sc) for s, sc in ranked if s != symptom]
    if suspects is None:
        pool = ranked_non_symptom if ranked_non_symptom else ranked
        candidate_names = [s for s, _ in pool[:top_k]]
    else:
        candidate_names = list(suspects[:top_k])

    suspect_results: Dict[str, Dict[str, float]] = {}
    best_root = candidate_names[0] if candidate_names else services[0]
    best_reduction = -1.0

    for svc in candidate_names:
        s_idx = services.index(svc)
        eps_cf = eps.copy()
        eps_cf[s_idx] = 0.0
        x_cf = M_prop @ eps_cf
        cf_sym = float(x_cf[sym_idx])
        if base_sym > 1e-6:
            red_pct = float(np.clip(100.0 * (base_sym - cf_sym) / base_sym, 0.0, 100.0))
        else:
            red_pct = 0.0
        suspect_results[svc] = {
            "error_reduction_pct": red_pct,
            "baseline_symptom": base_sym,
            "counterfactual_symptom": cf_sym,
        }
        if red_pct > best_reduction:
            best_reduction = red_pct
            best_root = svc

    return {
        "verified_root": best_root,
        "error_reduction_pct": float(max(0.0, best_reduction)),
        "suspect_results": suspect_results,
        "top_suspects": (ranked_non_symptom if ranked_non_symptom else ranked)[:top_k],
    }


def explain_path(
    A: np.ndarray,
    services: List[str],
    root: str,
    symptom: str = "API_Gateway",
) -> str:
    """Find highest-confidence causal propagation path using Dijkstra over -log(weight + 1e-6)."""
    if root not in services or symptom not in services:
        return f"{root} -> {symptom} (unavailable)"
    if root == symptom:
        return root

    G = nx.DiGraph()
    G.add_nodes_from(services)
    for i, u in enumerate(services):
        for j, v in enumerate(services):
            w = float(A[i, j])
            if i != j and w > 0.0:
                cost = float(-np.log(max(w, 0.0) + 1e-6))
                # Keep edge costs non-negative for Dijkstra.
                G.add_edge(u, v, weight=max(cost, 1e-6), causal_weight=w)

    try:
        path = nx.dijkstra_path(G, source=root, target=symptom, weight="weight")
        return " -> ".join(path)
    except nx.NetworkXNoPath:
        return f"{root} (no causal path to {symptom})"
