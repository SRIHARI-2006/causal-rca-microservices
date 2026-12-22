---
title: Causal RCA for Microservices
emoji: 🔍
colorFrom: slate
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
short_description: Topology-aware causal discovery and counterfactual replay for microservices
---

# Causal Root Cause Analysis for Microservices

**Topology-Aware Temporal Causal Discovery + Counterfactual Replay Verification**

## Problem
In distributed microservice architectures (`API_Gateway -> Order -> Payment -> Database`, alongside unrelated services such as `Auth`), a single upstream fault cascades across downstream dependencies and triggers concurrent alerts. Correlation-based or magnitude-only detectors frequently misidentify downstream aggregators (`API_Gateway`) or noisy unrelated services (`Auth`) as the root cause.

## 5-Step Pipeline
1. **Robust Anomaly Detection (`detect_anomalies`)**: Computes per-metric Robust Z-scores `(x - median) / (IQR + 1e-6)` across `cpu`, `memory`, `latency`, and `error_rate`, extracting sustained anomaly onset timestamps (`t_onset`).
2. **Topology Masking (`build_topology_mask`)**: Builds a symmetric binary call-graph adjacency mask `M` with zero diagonal to prune impossible cross-service links (isolating `Auth`).
3. **Temporal-Aware Neural Granger (`build_causal_graph`)**: Combines `M` with temporal precedence (`t_onset[u] <= t_onset[v]`) and a lightweight CPU PyTorch masked lagged predictor to infer a weighted causal DAG `A*`.
4. **Root Cause Ranking (`rank_root_causes`)**: Runs Weighted Personalized PageRank over the reversed causal graph (`effect -> cause`) seeded by anomaly severity.
5. **Path Explanation (`explain_path`)**: Extracts the highest-confidence propagation path via Dijkstra over `-log(weight + 1e-6)`.

## Counterfactual Replay Verification
To move beyond correlational ranking, `counterfactual_replay` fits non-negative structural propagation gains strictly along the learned DAG support (`A* > 0`), isolates each top-2 suspect's exogenous fault residual (`do(eps_s = 0)`), replays forward through the causal graph, and verifies the true root cause by measuring `% error reduction` at `API_Gateway`.

## Local Run Commands
Run the CLI evaluation and generate `causal_rca/causal_graph.png`:
```bash
python causal_rca/main.py
```

Launch the interactive Gradio web interface locally:
```bash
python app.py
```
