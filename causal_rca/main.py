from pathlib import Path

from evaluate import run_evaluation


def _format_onset_order(t_onset: dict) -> str:
    ordered = sorted(
        [(svc, ts) for svc, ts in t_onset.items() if ts is not None],
        key=lambda kv: kv[1],
    )
    if not ordered:
        return "None detected"
    return " -> ".join(f"{svc} ({ts.strftime('%H:%M:%S')})" for svc, ts in ordered)


def main() -> None:
    baseline_table, ablation_table, summary = run_evaluation(save_plot=True)

    print("=== Causal Root Cause Analysis for Microservice Systems ===")
    print("(Topology-Aware Temporal Causal Discovery + Counterfactual Replay Proof)\n")

    for sc in summary["scenarios"]:
        print(f"--- Scenario: {sc['name']} (GT Root: {sc['ground_truth_root']}) ---")
        print(f"t_onset order: {_format_onset_order(sc['t_onset'])}")

        top_k = sc["ppr_ranking"][:3]
        scores_str = ", ".join(f"{svc}={score:.4f}" for svc, score in top_k)
        print(f"Top-3 root cause scores (PPR): {scores_str}")

        replay = sc["replay"]
        print("Counterfactual Replay (% error reduction at API_Gateway):")
        for svc, res in replay["suspect_results"].items():
            print(f"  - Zero {svc}: {res['error_reduction_pct']:.2f}%")
        print(
            f"Verified Root Cause: {replay['verified_root']} "
            f"(Proof: {replay['error_reduction_pct']:.2f}% error reduction)"
        )
        print(f"Propagation Path: {sc['path_str']}\n")

    print("### (a) Baseline Comparison")
    print(baseline_table)
    print("\n### (b) Ablation Study")
    print(ablation_table)

    plot_path = summary.get("plot_path")
    if plot_path and Path(plot_path).exists():
        print(f"\nSaved visualization: {plot_path}")
    else:
        raise FileNotFoundError("Expected causal_rca/causal_graph.png to be created.")


if __name__ == "__main__":
    main()
