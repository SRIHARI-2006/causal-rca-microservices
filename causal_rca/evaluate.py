from pathlib import Path
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from data import SCENARIOS, SERVICES, simulate_scenario
from pipeline import build_causal_graph, build_topology_mask, detect_anomalies
from rca import counterfactual_replay, explain_path, rank_root_causes


def _ranking_metrics(ranked_services: List[str], true_root: str) -> Tuple[float, float, float]:
    """Return (PR@1, PR@3, MRR) for a single scenario."""
    if true_root not in ranked_services:
        return 0.0, 0.0, 0.0
    pos = ranked_services.index(true_root) + 1
    pr1 = 1.0 if pos <= 1 else 0.0
    pr3 = 1.0 if pos <= 3 else 0.0
    mrr = 1.0 / pos
    return pr1, pr3, mrr


def _apply_replay_order(
    ranked_pairs: List[Tuple[str, float]],
    replay_result: Dict[str, object],
) -> List[str]:
    """Promote the counterfactually verified root among the top-2 suspects."""
    names = [s for s, _ in ranked_pairs]
    verified = str(replay_result["verified_root"])
    if verified in names[:2] and names[0] != verified:
        names.remove(verified)
        names.insert(0, verified)
    return names


def _pearson_baseline(anomaly_df: pd.DataFrame, services: List[str], symptom: str = "API_Gateway") -> List[str]:
    """Rank services by absolute Pearson correlation with symptom anomaly series."""
    sym_series = anomaly_df[symptom]
    scores = {}
    for svc in services:
        if svc == symptom:
            scores[svc] = 0.0
            continue
        corr = anomaly_df[svc].corr(sym_series)
        scores[svc] = 0.0 if pd.isna(corr) else abs(float(corr))
    return [s for s, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def _anomaly_only_baseline(anomaly_df: pd.DataFrame, services: List[str]) -> List[str]:
    """Rank services purely by peak anomaly Z-score magnitude (no graph)."""
    scores = {svc: float(anomaly_df[svc].max()) for svc in services}
    return [s for s, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]


def _format_markdown_table(rows: List[Dict[str, object]], columns: List[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body = []
    for row in rows:
        vals = []
        for col in columns:
            v = row[col]
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        body.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep] + body)


def save_causal_graph_plot(
    A: np.ndarray,
    services: List[str],
    root: str,
    symptom: str = "API_Gateway",
    path_str: str = "",
    output_path: str = "",
) -> Path:
    """Save causal_graph.png showing the learned DAG, weights, root (red), symptom (orange), and bold path."""
    out_file = Path(output_path) if output_path else Path(__file__).resolve().parent / "causal_graph.png"
    G = nx.DiGraph()
    G.add_nodes_from(services)
    for i, u in enumerate(services):
        for j, v in enumerate(services):
            w = float(A[i, j])
            if i != j and w > 0.0:
                G.add_edge(u, v, weight=w)

    # Deterministic clean layout matching the microservice call chain + isolated Auth.
    pos = {
        "Database": (0.0, 0.45),
        "Payment": (1.8, 0.45),
        "Order": (3.6, 0.45),
        "API_Gateway": (5.4, 0.45),
        "Auth": (2.7, -0.55),
    }
    for idx, svc in enumerate(services):
        if svc not in pos:
            pos[svc] = (idx * 1.4, 0.0)

    path_nodes = [p.strip() for p in path_str.split("->")] if "->" in path_str else []
    path_edges = set(zip(path_nodes[:-1], path_nodes[1:]))

    node_colors = []
    for svc in G.nodes():
        if svc == root:
            node_colors.append("#d62728")  # Red: root cause
        elif svc == symptom:
            node_colors.append("#ff7f0e")  # Orange: symptom API_Gateway
        elif svc == "Auth":
            node_colors.append("#6c7a89")  # Slate gray: unrelated service
        else:
            node_colors.append("#4e79a7")  # Blue: intermediate service

    fig, ax = plt.subplots(figsize=(11.2, 5.0), dpi=160)
    ax.set_facecolor("#ffffff")
    nx.draw_networkx_nodes(
        G,
        pos,
        node_color=node_colors,
        node_size=4400,
        edgecolors="#222222",
        linewidths=1.8,
        ax=ax,
    )
    nx.draw_networkx_labels(
        G,
        pos,
        font_size=8.8,
        font_weight="bold",
        font_color="white",
        ax=ax,
    )

    regular_edges = [e for e in G.edges() if e not in path_edges]
    bold_edges = [e for e in G.edges() if e in path_edges]

    if regular_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=regular_edges,
            width=1.8,
            edge_color="#6c757d",
            arrows=True,
            arrowsize=22,
            min_source_margin=36,
            min_target_margin=36,
            ax=ax,
        )
    if bold_edges:
        nx.draw_networkx_edges(
            G,
            pos,
            edgelist=bold_edges,
            width=4.0,
            edge_color="#b22222",
            arrows=True,
            arrowsize=28,
            min_source_margin=36,
            min_target_margin=36,
            ax=ax,
        )

    edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(
        G,
        pos,
        edge_labels=edge_labels,
        font_size=9.5,
        font_weight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#fff8e7", "edgecolor": "#cccccc"},
        ax=ax,
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=f"Root Cause ({root})", markerfacecolor="#d62728", markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label=f"Symptom ({symptom})", markerfacecolor="#ff7f0e", markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label="Intermediate Service", markerfacecolor="#4e79a7", markersize=11),
        plt.Line2D([0], [0], marker="o", color="w", label="Unrelated (Auth)", markerfacecolor="#6c7a89", markersize=11),
        plt.Line2D([0], [0], color="#b22222", lw=3.5, label="Propagation Path"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.5)
    ax.set_xlim(-0.85, 6.25)
    ax.set_ylim(-1.15, 1.05)
    ax.set_title(
        f"Learned Causal DAG (A*) — Root: {root} | Path: {path_str or 'N/A'}",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)
    return out_file


def run_evaluation(save_plot: bool = True) -> Tuple[str, str, Dict[str, object]]:
    """Run all 3 fault scenarios, print baseline and ablation Markdown tables, and save plot."""
    methods = ["Pearson Correlation", "Anomaly-Only", "Base Granger (no mask)", "Our Method"]
    ablation_steps = ["Base", "+Topology Mask", "+Temporal Precedence", "+Counterfactual Replay"]

    baseline_stats = {m: [] for m in methods}
    ablation_stats = {a: [] for a in ablation_steps}
    scenario_artifacts: List[Dict[str, object]] = []

    for sc in SCENARIOS:
        sc_name = str(sc["name"])
        seed = int(sc["seed"])
        metrics_df, call_edges, gt_root, gt_path = simulate_scenario(sc_name, seed=seed)
        anomaly_df, t_onset = detect_anomalies(metrics_df, services=SERVICES)
        mask = build_topology_mask(SERVICES, call_edges)

        # 1) Pearson Correlation baseline
        t0 = time.perf_counter()
        pearson_rank = _pearson_baseline(anomaly_df, SERVICES, symptom="API_Gateway")
        dt = time.perf_counter() - t0
        baseline_stats["Pearson Correlation"].append((*_ranking_metrics(pearson_rank, gt_root), dt))

        # 2) Anomaly-Only baseline
        t0 = time.perf_counter()
        anom_rank = _anomaly_only_baseline(anomaly_df, SERVICES)
        dt = time.perf_counter() - t0
        baseline_stats["Anomaly-Only"].append((*_ranking_metrics(anom_rank, gt_root), dt))

        # 3) Base Granger (no topology mask, no temporal precedence, no replay)
        t0 = time.perf_counter()
        A_base = build_causal_graph(
            metrics_df, mask, t_onset, services=SERVICES, use_mask=False, use_temporal=False, seed=seed
        )
        base_pairs = rank_root_causes(A_base, anomaly_df, SERVICES)
        dt_base = time.perf_counter() - t0
        base_rank = [s for s, _ in base_pairs]
        baseline_stats["Base Granger (no mask)"].append((*_ranking_metrics(base_rank, gt_root), dt_base))
        ablation_stats["Base"].append((*_ranking_metrics(base_rank, gt_root), dt_base))

        # 4) Ablation: +Topology Mask
        t0 = time.perf_counter()
        A_topo = build_causal_graph(
            metrics_df, mask, t_onset, services=SERVICES, use_mask=True, use_temporal=False, seed=seed
        )
        topo_pairs = rank_root_causes(A_topo, anomaly_df, SERVICES)
        dt_topo = time.perf_counter() - t0
        topo_rank = [s for s, _ in topo_pairs]
        ablation_stats["+Topology Mask"].append((*_ranking_metrics(topo_rank, gt_root), dt_topo))

        # 5) Ablation: +Temporal Precedence (DAG A*)
        t0 = time.perf_counter()
        A_star = build_causal_graph(
            metrics_df, mask, t_onset, services=SERVICES, use_mask=True, use_temporal=True, seed=seed
        )
        temp_pairs = rank_root_causes(A_star, anomaly_df, SERVICES)
        dt_temp = time.perf_counter() - t0
        temp_rank = [s for s, _ in temp_pairs]
        ablation_stats["+Temporal Precedence"].append((*_ranking_metrics(temp_rank, gt_root), dt_temp))

        # 6) Our Method / Ablation: +Counterfactual Replay
        t0 = time.perf_counter()
        replay = counterfactual_replay(A_star, anomaly_df, SERVICES, symptom="API_Gateway", top_k=2)
        dt_cf = dt_temp + (time.perf_counter() - t0)
        our_rank = _apply_replay_order(temp_pairs, replay)
        baseline_stats["Our Method"].append((*_ranking_metrics(our_rank, gt_root), dt_cf))
        ablation_stats["+Counterfactual Replay"].append((*_ranking_metrics(our_rank, gt_root), dt_cf))

        path_str = explain_path(A_star, SERVICES, str(replay["verified_root"]), symptom="API_Gateway")
        scenario_artifacts.append(
            {
                "name": sc_name,
                "ground_truth_root": gt_root,
                "ground_truth_path": gt_path,
                "t_onset": t_onset,
                "A_star": A_star,
                "ppr_ranking": temp_pairs,
                "replay": replay,
                "path_str": path_str,
            }
        )

    def _summarize(stats_dict: Dict[str, List[Tuple[float, float, float, float]]], label_col: str) -> List[Dict[str, object]]:
        rows = []
        for name, entries in stats_dict.items():
            arr = np.array(entries, dtype=np.float64)
            rows.append(
                {
                    label_col: name,
                    "PR@1": float(arr[:, 0].mean()),
                    "PR@3": float(arr[:, 1].mean()),
                    "MRR": float(arr[:, 2].mean()),
                    "Runtime_s": float(arr[:, 3].mean()),
                }
            )
        return rows

    baseline_table = _format_markdown_table(
        _summarize(baseline_stats, "Method"), ["Method", "PR@1", "PR@3", "MRR", "Runtime_s"]
    )
    ablation_table = _format_markdown_table(
        _summarize(ablation_stats, "Configuration"), ["Configuration", "PR@1", "PR@3", "MRR", "Runtime_s"]
    )

    plot_path = None
    if save_plot and scenario_artifacts:
        rep = scenario_artifacts[0]  # Database Overload: full 4-hop chain + Auth distractor
        plot_path = save_causal_graph_plot(
            rep["A_star"],
            SERVICES,
            root=str(rep["replay"]["verified_root"]),
            symptom="API_Gateway",
            path_str=str(rep["path_str"]),
        )

    summary = {"scenarios": scenario_artifacts, "plot_path": str(plot_path) if plot_path else None}
    return baseline_table, ablation_table, summary


if __name__ == "__main__":
    b_tbl, a_tbl, info = run_evaluation(save_plot=True)
    print("### Baseline Comparison")
    print(b_tbl)
    print("\n### Ablation Study")
    print(a_tbl)
    if info["plot_path"]:
        print(f"\nSaved graph visualization: {info['plot_path']}")
