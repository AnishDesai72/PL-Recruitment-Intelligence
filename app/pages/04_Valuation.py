"""
app/pages/04_Valuation.py
=========================
Valuation & Undervalued Players Page (Release 1 — Prompt 12c).
Shows estimated values at the 2024-25 season snapshot date (2025-06-01),
comparison against Transfermarkt reference value, potentially undervalued
candidates, model accuracy summary (including bucket MAEs), and TreeSHAP drivers.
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

from app.components.charts import chart_valuation_scatter  # noqa: E402
from app.components.ui import (  # noqa: E402
    cached_platform_kpis,
    cached_scouting_catalog,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(page_title="Valuation — PL Recruitment", page_icon="💶", layout="wide")


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    val_svc = services["valuation"]

    st.title("💶 Market Valuation & Potentially Undervalued Players")
    st.markdown(
        f"{provenance_tag('Model')} Strict 5-fold GroupKFold OOF XGBoost estimates at 2024-25 snapshot (`2025-06-01`) | "
        f"{provenance_tag('Observed')} Transfermarkt snapshot reference values",
        unsafe_allow_html=True,
    )

    run_meta = val_svc.get_active_model_metadata()
    metrics = (run_meta.get("metrics_json") or {}) if run_meta else {}
    oof = metrics.get("oof_2024_25") or {}
    oot_all = metrics.get("oot_2025_26_all") or {}
    ctx_base = metrics.get("context_baseline_oot_all") or {}

    # Top Model Reliability Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Valuation Run", run_meta.get("model_version", "N/A"))
    c2.metric(
        "2024-25 Strict OOF MAE",
        f"€{oof.get('mae_m', 'N/A')}M",
        delta=f"R²(log)={oof.get('r2_log', 'N/A')}",
    )
    c3.metric(
        "Out-of-Time MAE (Holdout)",
        f"€{oot_all.get('mae_m', 'N/A')}M",
        delta=f"vs Context €{ctx_base.get('mae_m', 'N/A')}M",
    )
    c4.metric(
        "Median APE (OOF / OOT)",
        f"{oof.get('median_ape_pct', 'N/A')}% / {oot_all.get('median_ape_pct', 'N/A')}%",
    )

    catalog = cached_scouting_catalog(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )
    uv_df = val_svc.get_undervalued_players()

    # Main Tabs: Potentially Undervalued Screener vs Full Pool Scatter & Bucket Reliability
    tab_uv, tab_scatter, tab_shap = st.tabs(
        [
            "Potentially Undervalued Players",
            "Model vs Reference Scatter & Reliability",
            "Player Valuation Explainer (TreeSHAP)",
        ]
    )

    with tab_uv:
        st.subheader("Potentially Undervalued Players According to the Model")
        st.caption(
            "Filtered strictly to High/Medium confidence, >= 450 minutes, Model Gap >= +25% AND >= +€2.0M, "
            "with a qualifying Transfermarkt snapshot value within 270 days."
        )
        if uv_df.empty:
            st.info("No undervalued candidates found.")
        else:
            f1, f2, f3 = st.columns(3)
            pos_opts = sorted(uv_df["primary_position"].dropna().unique().tolist())
            sel_pos = f1.multiselect("Filter Position", pos_opts, default=[])
            lg_opts = sorted(uv_df["league_name"].dropna().unique().tolist())
            sel_lg = f2.multiselect("Filter League", lg_opts, default=[])
            sel_conf = f3.multiselect(
                "Confidence Tier", ["high", "medium"], default=["high", "medium"]
            )

            sub_uv = uv_df.copy()
            if sel_pos:
                sub_uv = sub_uv[sub_uv["primary_position"].isin(sel_pos)]
            if sel_lg:
                sub_uv = sub_uv[sub_uv["league_name"].isin(sel_lg)]
            if sel_conf:
                sub_uv = sub_uv[sub_uv["confidence_level"].isin(sel_conf)]

            disp = sub_uv.copy()
            disp["Confidence"] = disp["confidence_level"].map(confidence_badge)
            disp["Model (€M)"] = (disp["model_value_eur"] / 1e6).round(2)
            disp["TM Ref (€M)"] = (disp["reference_value_eur"] / 1e6).round(2)
            disp["Gap (€M)"] = (disp["value_delta_eur"] / 1e6).round(2)
            disp["Club Display"] = disp.apply(
                lambda r: (
                    f"{r['club_name']} ({r['also_played_for']})"
                    if r["also_played_for"]
                    else r["club_name"]
                ),
                axis=1,
            )
            cols = [
                "full_name",
                "primary_position",
                "Club Display",
                "league_name",
                "Model (€M)",
                "TM Ref (€M)",
                "Gap (€M)",
                "value_delta_pct",
                "performance_score",
                "Confidence",
            ]
            st.dataframe(
                disp[cols].rename(
                    columns={
                        "full_name": "Player",
                        "primary_position": "Pos",
                        "league_name": "League",
                        "value_delta_pct": "Gap %",
                        "performance_score": "Perf Score",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

    with tab_scatter:
        col_sc, col_bk = st.columns([3, 2])
        with col_sc:
            st.subheader("Estimated Model Value vs Transfermarkt Snapshot")
            scatter_df = catalog[
                catalog["model_value_eur"].notna() & catalog["reference_value_eur"].notna()
            ].rename(columns={"primary_club_name": "club_name"})
            st.plotly_chart(chart_valuation_scatter(scatter_df), use_container_width=True)
        with col_bk:
            st.subheader("Value-Bucket Cross-Validated Error (OOF MAE)")
            st.caption("Data/model reliability indicator, not statistical certainty.")
            buckets = oof.get("bucket_mae_m") or {}
            b_counts = oof.get("bucket_counts") or {}
            b_rows = [
                {"Value Bucket": k, "Players (n)": b_counts.get(k, 0), "OOF MAE (€M)": v}
                for k, v in buckets.items()
            ]
            if b_rows:
                st.dataframe(pd.DataFrame(b_rows), use_container_width=True, hide_index=True)

            comp_tbl = metrics.get("model_comparison") or {}
            if comp_tbl:
                st.subheader("Out-of-Time Model Comparison")
                c_rows = [
                    {
                        "Model": m,
                        "OOT MAE (€M)": d.get("oot_all_mae_m"),
                        "Unseen MAE (€M)": d.get("oot_unseen_mae_m"),
                        "OOT R²(log)": d.get("oot_all_r2_log"),
                    }
                    for m, d in comp_tbl.items()
                ]
                st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

    with tab_shap:
        st.subheader("Deterministic Feature Attributions (XGBoost TreeSHAP)")
        qualified = catalog[catalog["minutes_total"].fillna(0) >= 450].copy()
        if not qualified.empty:
            p_opts = {
                f"{r['full_name']} ({r['primary_position']} — {r['primary_club_name']})": int(
                    r["player_id"]
                )
                for _, r in qualified.iterrows()
            }
            default_k = next(
                (k for k in p_opts if "Mason Greenwood" in k or "Carlos Baleba" in k),
                list(p_opts.keys())[0],
            )
            sel_p = st.selectbox(
                "Select Player for Feature Attribution",
                list(p_opts.keys()),
                index=list(p_opts.keys()).index(default_k),
            )
            sel_pid = p_opts[sel_p]
            p_row = qualified[qualified["player_id"] == sel_pid].iloc[0]

            shap_res = val_svc.get_player_shap_drivers(sel_pid)
            if shap_res is None:
                st.warning("Could not compute TreeSHAP attributions for this player.")
            else:
                s1, s2, s3 = st.columns(3)
                s1.metric(
                    "Stored OOF Estimate",
                    (
                        f"€{float(p_row['model_value_eur'])/1e6:.2f}M"
                        if pd.notna(p_row["model_value_eur"])
                        else "N/A"
                    ),
                )
                s2.metric("Full-Refit Estimate", f"€{shap_res['predicted_value_eur']/1e6:.2f}M")
                s3.metric(
                    "TM Snapshot Reference",
                    (
                        f"€{float(p_row['reference_value_eur'])/1e6:.2f}M"
                        if pd.notna(p_row["reference_value_eur"])
                        else "No snapshot value"
                    ),
                )
                st.caption(val_svc.get_value_bucket_reliability(p_row.get("reference_value_eur")))

                drivers = shap_res["top_positive_drivers"] + shap_res["top_negative_drivers"]
                if drivers:
                    d_df = pd.DataFrame(drivers).sort_values("shap_log")
                    d_df["Direction"] = d_df["shap_log"].apply(
                        lambda v: "Positive (+)" if v >= 0 else "Negative (-)"
                    )
                    fig_sh = px.bar(
                        d_df,
                        x="shap_log",
                        y="feature",
                        color="Direction",
                        orientation="h",
                        color_discrete_map={"Positive (+)": "#16a34a", "Negative (-)": "#dc2626"},
                        labels={"shap_log": "Log-Value Contribution (SHAP)", "feature": "Feature"},
                    )
                    fig_sh.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
                    st.plotly_chart(fig_sh, use_container_width=True)

    render_caveat_footer("valuation")


if __name__ == "__main__":
    main()
