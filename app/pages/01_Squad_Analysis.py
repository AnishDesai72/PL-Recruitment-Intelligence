"""
app/pages/01_Squad_Analysis.py
==============================
Squad Analysis Page (Release 1 — Prompt 12a).
Shows PL club squad KPIs, position strength vs target, need priorities,
data-limited position flags, and full roster with confidence badges & multi-club notes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import (  # noqa: E402
    chart_need_components,
    chart_position_strength_vs_target,
)
from app.components.ui import (  # noqa: E402
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(page_title="Squad Analysis — PL Recruitment", page_icon="🏟️", layout="wide")


def main() -> None:
    render_sidebar_header()
    services = get_services()
    squad_svc = services["squad"]

    st.title("🏟️ Squad Intelligence & Positional Needs")
    st.markdown(
        f"{provenance_tag('Derived')} Position strength, depth, age risk & need priorities | "
        f"{provenance_tag('Observed')} 2024-25 squad memberships & snapshot values",
        unsafe_allow_html=True,
    )

    pl_clubs = squad_svc.get_pl_clubs_list()
    if not pl_clubs:
        st.error("No Premier League clubs found in database.")
        return

    club_options = {c["club_name"]: int(c["club_id"]) for c in pl_clubs}
    default_idx = (
        list(club_options.keys()).index("Arsenal FC") if "Arsenal FC" in club_options else 0
    )
    selected_club = st.selectbox(
        "Select Premier League Club", list(club_options.keys()), index=default_idx
    )
    club_id = club_options[selected_club]

    overview = squad_svc.get_club_squad_overview(club_id)
    kpis = overview["kpis"]
    needs_df = overview["needs_df"]
    roster_df = overview["roster_df"]

    # KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Squad Size", f"{kpis['squad_size']}")
    c2.metric(
        "Avg Age (Snapshot)",
        f"{kpis['avg_age']} yrs" if kpis["avg_age"] is not None else "Insufficient data",
    )
    c3.metric(
        "Avg TM Value",
        (
            f"€{kpis['avg_market_value_m']:.2f}M"
            if kpis["avg_market_value_m"] is not None
            else "Insufficient data"
        ),
    )
    c4.metric("Strongest Position", kpis["strongest_position"])
    c5.metric("Weakest Position", kpis["weakest_position"])
    c6.metric("#1 Recruitment Priority", kpis["top_priority"])

    # Charts Row
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Position Strength vs PL 75th-Percentile Target")
        st.plotly_chart(chart_position_strength_vs_target(needs_df), use_container_width=True)
    with col_b:
        st.subheader("Recruitment Need Score by Position")
        st.plotly_chart(chart_need_components(needs_df), use_container_width=True)

    # Need Breakdown Table (honest handling of data-limited positions)
    st.subheader("Positional Need & Risk Decomposition")
    if not needs_df.empty:
        disp_needs = needs_df.copy()
        disp_needs["Priority"] = disp_needs.apply(
            lambda r: "Insufficient data" if r["data_limited"] else f"#{int(r['priority'])}", axis=1
        )
        for col in [
            "position_strength",
            "depth_score",
            "weakness",
            "depth_risk",
            "age_risk",
            "performance_gap",
            "need_score",
        ]:
            disp_needs[col] = disp_needs.apply(
                lambda r: (
                    "Insufficient data"
                    if r["data_limited"] or pd.isna(r[col])
                    else f"{float(r[col]):.1f}"
                ),
                axis=1,
            )
        show_cols = [
            "position",
            "position_group",
            "Priority",
            "need_score",
            "position_strength",
            "depth_score",
            "weakness",
            "depth_risk",
            "age_risk",
            "performance_gap",
            "n_players",
            "n_scored",
            "ideal_depth",
            "status_label",
        ]
        st.dataframe(
            disp_needs[show_cols].rename(
                columns={
                    "position": "Pos",
                    "position_group": "Group",
                    "need_score": "Need Score",
                    "position_strength": "Strength",
                    "depth_score": "Depth",
                    "weakness": "Weakness",
                    "depth_risk": "Depth Risk",
                    "age_risk": "Age Risk",
                    "performance_gap": "Perf Gap",
                    "n_players": "Headcount",
                    "n_scored": "Scored",
                    "ideal_depth": "Ideal Depth",
                    "status_label": "Data Status",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        dl_positions = needs_df[needs_df["data_limited"]]["position"].tolist()
        if dl_positions:
            st.warning(
                f"**Data-limited positions flagged:** {', '.join(dl_positions)}. "
                f"These positions have no scored 2024-25 outfield players (e.g. Goalkeepers excluded in R1 or "
                f"newly promoted rosters) and are shown as **Insufficient data**, never as zero or weak."
            )

    # Full Squad Roster Table
    st.markdown("---")
    st.subheader(f"{selected_club} — 2024-25 Product-Season Squad Roster")
    if not roster_df.empty:
        r_disp = roster_df.copy()
        r_disp["Confidence"] = r_disp["confidence_level"].map(confidence_badge)
        r_disp["Perf Score"] = r_disp.apply(
            lambda r: (
                "Low sample"
                if bool(r["is_low_sample"]) and pd.notna(r["performance_score"])
                else (
                    f"{float(r['performance_score']):.1f}"
                    if pd.notna(r["performance_score"])
                    else "Insufficient data"
                )
            ),
            axis=1,
        )
        r_disp["Snapshot TM (€M)"] = r_disp["market_value_eur"].apply(
            lambda v: f"€{float(v)/1e6:.2f}M" if pd.notna(v) else "No recent TM value"
        )
        r_cols = [
            "full_name",
            "primary_position",
            "age_at_snapshot",
            "club_minutes",
            "club_appearances",
            "Perf Score",
            "Snapshot TM (€M)",
            "Confidence",
            "also_played_for",
        ]
        st.dataframe(
            r_disp[r_cols].rename(
                columns={
                    "full_name": "Player",
                    "primary_position": "Pos",
                    "age_at_snapshot": "Age",
                    "club_minutes": "Club Mins",
                    "club_appearances": "Apps",
                    "also_played_for": "Multi-Club Note",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    render_caveat_footer("squad")


if __name__ == "__main__":
    main()
