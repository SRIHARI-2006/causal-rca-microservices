import inspect
from pathlib import Path
import sys
from typing import Dict, Tuple

import gradio as gr

ROOT_DIR = Path(__file__).resolve().parent
CAUSAL_RCA_DIR = ROOT_DIR / "causal_rca"
if str(CAUSAL_RCA_DIR) not in sys.path:
    sys.path.insert(0, str(CAUSAL_RCA_DIR))

from data import SCENARIOS, SERVICES, simulate_scenario
from evaluate import run_evaluation, save_causal_graph_plot
from pipeline import build_causal_graph, build_topology_mask, detect_anomalies
from rca import counterfactual_replay, explain_path, rank_root_causes

SCENARIO_NAMES = [str(sc["name"]) for sc in SCENARIOS]
SCENARIO_BY_NAME: Dict[str, Dict[str, object]] = {str(sc["name"]): sc for sc in SCENARIOS}
LIVE_GRAPH_PATH = ROOT_DIR / "causal_graph_live.png"


def _format_onset_order(t_onset: Dict[str, object]) -> str:
    ordered = sorted(
        [(svc, ts) for svc, ts in t_onset.items() if ts is not None],
        key=lambda kv: kv[1],
    )
    if not ordered:
        return "None detected"
    return " -> ".join(f"`{svc}` ({ts.strftime('%H:%M:%S')})" for svc, ts in ordered)


def run_live_diagnosis(scenario_name: str) -> Tuple[str, str]:
    sc_meta = SCENARIO_BY_NAME.get(scenario_name, SCENARIOS[0])
    seed = int(sc_meta["seed"])

    metrics_df, call_edges, gt_root, _ = simulate_scenario(scenario_name, seed=seed)
    anomaly_scores, t_onset = detect_anomalies(metrics_df, services=SERVICES)
    mask = build_topology_mask(SERVICES, call_edges)
    A_star = build_causal_graph(
        metrics_df,
        mask,
        t_onset,
        services=SERVICES,
        use_mask=True,
        use_temporal=True,
        seed=seed,
    )
    ppr_scores = rank_root_causes(A_star, anomaly_scores, SERVICES)
    replay = counterfactual_replay(A_star, anomaly_scores, SERVICES, symptom="API_Gateway", top_k=2)

    verified_root = str(replay["verified_root"])
    reduction_pct = float(replay["error_reduction_pct"])
    path_str = explain_path(A_star, SERVICES, verified_root, symptom="API_Gateway")

    graph_file = save_causal_graph_plot(
        A_star,
        SERVICES,
        root=verified_root,
        symptom="API_Gateway",
        path_str=path_str,
        output_path=str(LIVE_GRAPH_PATH),
    )

    match_label = "Exact Match" if verified_root == gt_root else f"Mismatch (GT: {gt_root})"
    top3_rows = "\n".join(
        f"| `{svc}` | `{score:.4f}` |" for svc, score in ppr_scores[:3]
    )
    suspect_rows = "\n".join(
        f"| `{svc}` | `{res['error_reduction_pct']:.2f}%` |"
        for svc, res in replay["suspect_results"].items()
    )

    summary_md = f"""### Diagnosis Summary

| Metric | Result |
| --- | --- |
| **Verified Root Cause** | `{verified_root}` |
| **Ground Truth Root** | `{gt_root}` ({match_label}) |
| **Counterfactual Proof** | `{reduction_pct:.2f}%` error reduction at `API_Gateway` |
| **Propagation Path** | `{path_str}` |

**Chronological Onset (`t_onset`)**
<br>{_format_onset_order(t_onset)}

#### Top-3 Personalized PageRank Scores
| Service | PPR Score |
| --- | --- |
{top3_rows}

#### Counterfactual Replay Verification (Top-2 Suspects)
| Intervention (`do(eps=0)`) | Error Reduction at `API_Gateway` |
| --- | --- |
{suspect_rows}
"""
    return summary_md, str(graph_file)


def run_benchmarks() -> Tuple[str, str]:
    baseline_table, ablation_table, _ = run_evaluation(save_plot=False)
    baseline_md = f"### Baseline Comparison\n\n{baseline_table}"
    ablation_md = f"### Ablation Study\n\n{ablation_table}"
    return baseline_md, ablation_md


theme = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#F8FAFC",
    body_background_fill_dark="#F8FAFC",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F8FAFC",
    background_fill_secondary_dark="#F8FAFC",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#E2E8F0",
    block_border_color_dark="#E2E8F0",
    block_border_width="1px",
    block_radius="10px",
    block_shadow="0 1px 3px rgba(15, 23, 42, 0.05)",
    body_text_color="#0F172A",
    body_text_color_dark="#0F172A",
    body_text_color_subdued="#475569",
    body_text_color_subdued_dark="#475569",
    button_primary_background_fill="#1E3A8A",
    button_primary_background_fill_hover="#334155",
    button_primary_text_color="#FFFFFF",
    button_primary_border_color="#1E3A8A",
    border_color_primary="#E2E8F0",
    input_background_fill="#FFFFFF",
    input_border_color="#CBD5E1",
)

custom_css = """
body, .gradio-container {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
}
.gradio-container {
    max-width: 1080px !important;
    margin: 0 auto !important;
    padding: 28px 24px 48px 24px !important;
}
.app-header {
    padding: 8px 0 18px 0;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 20px;
}
.app-header h1 {
    font-size: 1.75rem !important;
    font-weight: 650 !important;
    letter-spacing: -0.02em;
    color: #0F172A !important;
    margin: 0 0 6px 0 !important;
}
.app-header p {
    font-size: 0.95rem !important;
    color: #475569 !important;
    margin: 0 !important;
}
.tabs {
    margin-top: 4px !important;
}
.tab-nav {
    border-bottom: 1px solid #E2E8F0 !important;
    gap: 20px !important;
    margin-bottom: 20px !important;
}
.tab-nav button {
    font-weight: 500 !important;
    color: #475569 !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    padding: 10px 4px !important;
    background: transparent !important;
}
.tab-nav button.selected {
    color: #1E3A8A !important;
    border-bottom: 2px solid #1E3A8A !important;
    font-weight: 600 !important;
}
.card-panel {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    padding: 18px 20px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
}
code, pre {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.88em !important;
    background: #F1F5F9 !important;
    color: #0F172A !important;
    padding: 2px 5px;
    border-radius: 4px;
}
table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 10px 0 18px 0 !important;
}
th {
    background: #F8FAFC !important;
    color: #334155 !important;
    font-weight: 600 !important;
    text-align: left !important;
    border-bottom: 1px solid #CBD5E1 !important;
    padding: 8px 12px !important;
}
td {
    border-bottom: 1px solid #E2E8F0 !important;
    padding: 8px 12px !important;
}
.benchmark-spacer {
    margin-top: 16px !important;
}
"""

blocks_params = inspect.signature(gr.Blocks.__init__).parameters
blocks_kwargs = {"title": "Causal RCA for Microservices"}
if "theme" in blocks_params:
    blocks_kwargs["theme"] = theme
if "css" in blocks_params:
    blocks_kwargs["css"] = custom_css

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(
        """
        <div class="app-header">
            <h1>Causal Root Cause Analysis for Microservices</h1>
            <p>Topology-Aware Temporal Causal Discovery &amp; Counterfactual Replay Verification</p>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("Live Diagnosis"):
            with gr.Row(equal_height=True):
                scenario_dropdown = gr.Dropdown(
                    choices=SCENARIO_NAMES,
                    value=SCENARIO_NAMES[0],
                    label="Fault Scenario",
                    scale=4,
                )
                run_btn = gr.Button("Run Analysis", variant="primary", scale=1)

            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes=["card-panel"]):
                    diagnosis_md = gr.Markdown(
                        "Select a fault scenario above and click **Run Analysis** to discover the causal DAG and verify the root cause."
                    )
                with gr.Column(scale=6, elem_classes=["card-panel"]):
                    graph_img = gr.Image(type="filepath", show_label=False)

            run_btn.click(
                fn=run_live_diagnosis,
                inputs=[scenario_dropdown],
                outputs=[diagnosis_md, graph_img],
            )

        with gr.Tab("Benchmarks & Ablation"):
            eval_btn = gr.Button("Run Benchmark & Ablation Suite", variant="primary")
            with gr.Column(elem_classes=["card-panel", "benchmark-spacer"]):
                baseline_out = gr.Markdown(
                    "Click **Run Benchmark & Ablation Suite** to evaluate all 3 fault scenarios."
                )
            with gr.Column(elem_classes=["card-panel", "benchmark-spacer"]):
                ablation_out = gr.Markdown("")

            eval_btn.click(
                fn=run_benchmarks,
                inputs=[],
                outputs=[baseline_out, ablation_out],
            )

launch_params = inspect.signature(demo.launch).parameters
launch_kwargs = {}
if "theme" not in blocks_params and "theme" in launch_params:
    launch_kwargs["theme"] = theme
if "css" not in blocks_params and "css" in launch_params:
    launch_kwargs["css"] = custom_css

if __name__ == "__main__":
    demo.launch(**launch_kwargs)
