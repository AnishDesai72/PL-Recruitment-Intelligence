"""
app/pages/08_League_Analytics.py
================================
League Analytics Page (Release 2 — Prompt 16 / P10).
Explores Big-5 2024-25 product-season macro distributions: age vs value,
performance vs value, position distributions, PL club squad values, and
K-Means player archetype breakdowns.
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
    cached_platform_kpis,
    cached_scouting_catalog,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(page_title="League Analytics — PL Recruitment", page_icon="📊", layout="wide")


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    data_svc = services["data"]

    st.title("📊 Big-5 League & Market Analytics (Release 2)")
    st.markdown(
        f"{provenance_tag('Observed')} 2024-25 snapshot valuations & age curves | "
        f"{provenance_tag('Derived')} Pooled performance distributions | "
        f"{provenance_tag('Model')} K-Means player archetypes (`{kpis.get('clustering_model_version', 'N/A')}`)",
        unsafe_allow_html=True,
    )

    catalog = cached_scouting_catalog(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )
    qualified = catalog[
        (catalog["minutes_total"].fillna(0) >= 450) & (catalog["confidence_level"] != "low")
    ].copy()
    qualified["TM Snapshot (€M)"] = (
        pd.to_numeric(qualified["reference_value_eur"], errors="coerce") / 1e6
    ).round(2)
    qualified["Model Value (€M)"] = (
        pd.to_numeric(qualified["model_value_eur"], errors="coerce") / 1e6
    ).round(2)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Performance Score vs Snapshot Market Value")
        sub_pv = qualified[
            qualified["TM Snapshot (€M)"].notna() & qualified["performance_score"].notna()
        ]
        fig1 = px.scatter(
            sub_pv,
            x="performance_score",
            y="TM Snapshot (€M)",
            color="primary_league_name",
            hover_data=["full_name", "primary_position", "primary_club_name", "age_at_snapshot"],
            labels={
                "performance_score": "Performance Score (0–100)",
                "primary_league_name": "League",
            },
        )
        fig1.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        st.subheader("Age Curve vs Market Value Across Big-5 Leagues")
        sub_av = qualified[
            qualified["TM Snapshot (€M)"].notna() & qualified["age_at_snapshot"].notna()
        ]
        fig2 = px.scatter(
            sub_av,
            x="age_at_snapshot",
            y="TM Snapshot (€M)",
            color="position_group",
            hover_data=["full_name", "primary_position", "primary_club_name"],
            labels={
                "age_at_snapshot": "Age at 2025-06-01 Snapshot",
                "position_group": "Position Group",
            },
        )
        fig2.update_layout(height=380, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Premier League Club Average Snapshot Valuation")
        club_sum = data_svc.get_club_summary_table()
        pl_names = {c["club_name"] for c in data_svc.get_pl_clubs()}
        pl_sum = club_sum[club_sum["club_name"].isin(pl_names)].copy()
        if not pl_sum.empty:
            pl_sum["Avg Value (€M)"] = (
                pd.to_numeric(pl_sum["avg_market_value_eur"], errors="coerce") / 1e6
            ).round(2)
            pl_sum = pl_sum.sort_values("Avg Value (€M)", ascending=True)
            fig3 = px.bar(
                pl_sum,
                x="Avg Value (€M)",
                y="club_name",
                orientation="h",
                color="Avg Value (€M)",
                color_continuous_scale="Teal",
                labels={"club_name": "PL Club"},
            )
            fig3.update_layout(
                height=480, coloraxis_showscale=False, margin=dict(l=20, r=20, t=20, b=20)
            )
            st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.subheader("K-Means Archetype Breakdown by Position")
        pos_sel = st.selectbox(
            "Select Position Pool", ["ST", "W", "AM", "CM", "DM", "FB", "CB"], index=0
        )
        pos_sub = qualified[
            (qualified["primary_position"] == pos_sel) & qualified["cluster_name"].notna()
        ]
        if not pos_sub.empty:
            arch_stats = (
                pos_sub.groupby("cluster_name")
                .agg(
                    Players=("player_id", "count"),
                    Avg_Perf=("performance_score", "mean"),
                    Avg_Val_M=("Model Value (€M)", "mean"),
                    Avg_Age=("age_at_snapshot", "mean"),
                )
                .reset_index()
                .round(2)
            )
            st.dataframe(
                arch_stats.rename(columns={"cluster_name": "Archetype"}),
                use_container_width=True,
                hide_index=True,
            )

            fig4 = px.box(
                pos_sub,
                x="cluster_name",
                y="performance_score",
                color="cluster_name",
                labels={"cluster_name": "Archetype", "performance_score": "Performance Score"},
            )
            fig4.update_layout(height=340, showlegend=False, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig4, use_container_width=True)
        else:
            st.info("No archetype clusters found for this position.")

    render_caveat_footer("general")


if __name__ == "__main__":
    main()
