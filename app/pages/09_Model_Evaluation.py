"""
app/pages/09_Model_Evaluation.py
================================
Developer / Admin Model Evaluation Page (Release 2 — Prompt 16 / P10).
Displays versioned valuation, similarity, and clustering metrics: MAE, RMSE, R²,
out-of-time vs unseen-player vs context-baseline comparison, value-bucket MAEs,
clustering silhouette scores, dataset/feature/model versions, and optimizer logs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.ui import (  # noqa: E402
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)
from src.services.optimization_service import OptimizationService  # noqa: E402

st.set_page_config(page_title="Model Evaluation — PL Recruitment", page_icon="📈", layout="wide")


@st.cache_resource
def get_opt_service() -> OptimizationService:
    return OptimizationService()


def main() -> None:
    render_sidebar_header()
    services = get_services()
    data_svc = services["data"]
    val_svc = services["valuation"]
    opt_svc = get_opt_service()

    st.title("📈 Model Evaluation, Versioning & Diagnostics (Admin)")
    st.markdown(
        f"{provenance_tag('Model')} Out-of-time & grouped-CV model diagnostics, silhouette metrics & run registry",
        unsafe_allow_html=True,
    )

    val_run = val_svc.get_active_model_metadata()
    sim_run = data_svc.get_active_model_run("similarity")
    clust_run = data_svc.get_active_model_run("clustering")

    # 1. Registry Table
    st.subheader("Active Model Runs Registry")
    reg_rows = []
    for lbl, r in [
        ("Valuation (XGBoost)", val_run),
        ("Similarity (Cosine-kNN)", sim_run),
        ("Clustering (K-Means)", clust_run),
    ]:
        if r:
            reg_rows.append(
                {
                    "Pipeline": lbl,
                    "Model Version": r.get("model_version"),
                    "Model Kind": r.get("model_kind"),
                    "Feature Version": r.get("feature_version"),
                    "Trained At": str(r.get("training_date"))[:19],
                    "Artifact": r.get("artifact_path") or "DB Stored",
                }
            )
    if reg_rows:
        st.dataframe(pd.DataFrame(reg_rows), use_container_width=True, hide_index=True)

    # 2. Valuation Diagnostics
    st.markdown("---")
    st.subheader("Valuation Model Diagnostics (Zero-Leakage Evaluation)")
    metrics = (val_run.get("metrics_json") or {}) if val_run else {}
    oof = metrics.get("oof_2024_25") or {}
    oot_all = metrics.get("oot_2025_26_all") or {}
    oot_unseen = metrics.get("oot_2025_26_unseen") or {}
    gkf_diag = metrics.get("pooled_gkf_diagnostic") or {}
    ctx_base = metrics.get("context_baseline_oot_all") or {}

    eval_summary = [
        {
            "Evaluation Split": "Context-Only Ridge (Holdout All)",
            "Samples (n)": ctx_base.get("n"),
            "MAE (€M)": ctx_base.get("mae_m"),
            "RMSE (€M)": ctx_base.get("rmse_m"),
            "MdAPE (%)": ctx_base.get("median_ape_pct"),
            "R² (log)": ctx_base.get("r2_log"),
            "R² (€)": ctx_base.get("r2_eur"),
            "Signed Log Err": ctx_base.get("mean_signed_log_error"),
        },
        {
            "Evaluation Split": "XGBoost Out-of-Time Holdout (All Players)",
            "Samples (n)": oot_all.get("n"),
            "MAE (€M)": oot_all.get("mae_m"),
            "RMSE (€M)": oot_all.get("rmse_m"),
            "MdAPE (%)": oot_all.get("median_ape_pct"),
            "R² (log)": oot_all.get("r2_log"),
            "R² (€)": oot_all.get("r2_eur"),
            "Signed Log Err": oot_all.get("mean_signed_log_error"),
        },
        {
            "Evaluation Split": "XGBoost Out-of-Time Holdout (Unseen Players Only)",
            "Samples (n)": oot_unseen.get("n"),
            "MAE (€M)": oot_unseen.get("mae_m"),
            "RMSE (€M)": oot_unseen.get("rmse_m"),
            "MdAPE (%)": oot_unseen.get("median_ape_pct"),
            "R² (log)": oot_unseen.get("r2_log"),
            "R² (€)": oot_unseen.get("r2_eur"),
            "Signed Log Err": oot_unseen.get("mean_signed_log_error"),
        },
        {
            "Evaluation Split": "XGBoost Product-Season 5-Fold GroupKFold OOF",
            "Samples (n)": oof.get("n"),
            "MAE (€M)": oof.get("mae_m"),
            "RMSE (€M)": oof.get("rmse_m"),
            "MdAPE (%)": oof.get("median_ape_pct"),
            "R² (log)": oof.get("r2_log"),
            "R² (€)": oof.get("r2_eur"),
            "Signed Log Err": oof.get("mean_signed_log_error"),
        },
        {
            "Evaluation Split": "XGBoost Pooled GroupKFold (Diagnostic Only)",
            "Samples (n)": gkf_diag.get("n"),
            "MAE (€M)": gkf_diag.get("mae_m"),
            "RMSE (€M)": gkf_diag.get("rmse_m"),
            "MdAPE (%)": gkf_diag.get("median_ape_pct"),
            "R² (log)": gkf_diag.get("r2_log"),
            "R² (€)": gkf_diag.get("r2_eur"),
            "Signed Log Err": gkf_diag.get("mean_signed_log_error"),
        },
    ]
    st.dataframe(pd.DataFrame(eval_summary), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Candidate Model Out-of-Time MAE (€M)")
        comp = metrics.get("model_comparison") or {}
        if comp:
            comp_df = pd.DataFrame(
                [
                    {
                        "Model": k,
                        "Holdout All MAE (€M)": v.get("oot_all_mae_m"),
                        "Holdout Unseen MAE (€M)": v.get("oot_unseen_mae_m"),
                        "Holdout R²(log)": v.get("oot_all_r2_log"),
                    }
                    for k, v in comp.items()
                ]
            )
            fig_m = px.bar(
                comp_df.melt(
                    id_vars=["Model"],
                    value_vars=["Holdout All MAE (€M)", "Holdout Unseen MAE (€M)"],
                ),
                x="Model",
                y="value",
                color="variable",
                barmode="group",
                labels={"value": "MAE (€M)", "variable": "Split"},
            )
            fig_m.update_layout(height=340, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_m, use_container_width=True)

    with c2:
        st.subheader("K-Means Clustering Silhouette Summary")
        cl_metrics = clust_run.get("metrics_json") or {}
        if cl_metrics:
            cl_df = pd.DataFrame(
                [
                    {
                        "Position": pos,
                        "Pool (n)": m.get("n_players"),
                        "Chosen K": m.get("chosen_k"),
                        "Silhouette Score": m.get("silhouette"),
                    }
                    for pos, m in cl_metrics.items()
                ]
            )
            st.dataframe(cl_df, use_container_width=True, hide_index=True)

    # 3. Recent Optimization Runs
    st.markdown("---")
    st.subheader("Recent Transfer Optimization Runs Log")
    opt_logs = opt_svc.get_recent_runs(limit=15)
    if opt_logs.empty:
        st.info(
            "No optimization runs persisted yet. Run the CP-SAT Optimizer from the Recruitment page."
        )
    else:
        st.dataframe(opt_logs, use_container_width=True, hide_index=True)

    render_caveat_footer("general")


if __name__ == "__main__":
    main()
