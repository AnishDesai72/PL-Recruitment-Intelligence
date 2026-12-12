"""
app/Home.py
===========
Overview Page (Release 1 — Prompt 12a).
Shows product-season (2024-25) KPIs, top performers by position, potentially
undervalued players spotlight, and PL clubs with the highest positional recruitment need.
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.ui import (  # noqa: E402
    cached_platform_kpis,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(
    page_title="PL Recruitment Intelligence — Overview",
    page_icon="⚽",
    layout="wide",
)


def main() -> None:
    render_sidebar_header()
    services = get_services()
    kpis = cached_platform_kpis()

    st.title("⚽ Premier League Recruitment Intelligence Platform")
    st.markdown(
        f"Data-driven scouting, squad intelligence, similarity search, ML valuation, and "
        f"explainable shortlisting for the **{kpis.get('product_season', '2024-25')} product season**."
    )

    # KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tracked Leagues", f"{kpis.get('total_leagues', 5)}")
    c2.metric("Big-5 Clubs", f"{kpis.get('total_clubs', 110)}")
    c3.metric("PL Clubs Analyzed", f"{kpis.get('pl_clubs', 23)}")
    c4.metric("Scored Outfield Players", f"{kpis.get('scored_players', 0):,}")
    c5.metric("Potentially Undervalued", f"{kpis.get('undervalued_count', 0):,}")

    st.markdown(
        f"{provenance_tag('Derived')} Performance scores & squad priorities | "
        f"{provenance_tag('Model')} Out-of-fold ML valuations (`{kpis.get('valuation_model_version', 'N/A')}`)",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top Performers by Position (Big-5 Pooled)")
        st.markdown(
            f"{provenance_tag('Derived')} High/Medium Confidence, min 450 mins",
            unsafe_allow_html=True,
        )
        pos_choice = st.selectbox(
            "Select Position", ["ST", "W", "AM", "CM", "DM", "FB", "CB"], index=0
        )
        top_df = services["data"].get_top_performers_by_position(pos_choice, limit=10)
        if not top_df.empty:
            disp = top_df.copy()
            disp["Confidence"] = disp["confidence_level"].map(confidence_badge)
            disp = disp[
                [
                    "full_name",
                    "club_name",
                    "league_name",
                    "minutes_total",
                    "performance_score",
                    "league_relative_score",
                    "Confidence",
                ]
            ].rename(
                columns={
                    "full_name": "Player",
                    "club_name": "Club",
                    "league_name": "League",
                    "minutes_total": "Minutes",
                    "performance_score": "Perf Score",
                    "league_relative_score": "League Score",
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)
        else:
            st.info("No scored players available for this position.")

    with col_right:
        st.subheader("PL Clubs with Highest Positional Need")
        st.markdown(
            f"{provenance_tag('Derived')} Based on 2024-25 strength, depth, age & gap",
            unsafe_allow_html=True,
        )
        needs_df = services["squad"].get_league_highest_needs()
        if not needs_df.empty:
            top_needs = needs_df.head(12).copy()
            top_needs["need_score"] = top_needs["need_score"].astype(float)
            fig = px.bar(
                top_needs.sort_values("need_score", ascending=True),
                x="need_score",
                y="club_name",
                color="specific_position",
                orientation="h",
                text=top_needs.sort_values("need_score", ascending=True).apply(
                    lambda r: f"{r['specific_position']} ({r['need_score']:.1f})", axis=1
                ),
                labels={
                    "need_score": "Highest Position Need Score",
                    "club_name": "PL Club",
                    "specific_position": "Position",
                },
            )
            fig.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Squad needs not yet computed.")

    st.markdown("---")
    st.subheader("Potentially Undervalued Spotlight (Model vs Transfermarkt Snapshot)")
    st.markdown(
        f"{provenance_tag('Model')} Strict 5-fold GroupKFold OOF valuations | High/Medium confidence only",
        unsafe_allow_html=True,
    )
    uv_df = services["valuation"].get_undervalued_players()
    if not uv_df.empty:
        spot = uv_df.head(10).copy()
        spot["Confidence"] = spot["confidence_level"].map(confidence_badge)
        spot["Model (€M)"] = (spot["model_value_eur"] / 1e6).round(2)
        spot["TM Ref (€M)"] = (spot["reference_value_eur"] / 1e6).round(2)
        spot["Gap (€M)"] = (spot["value_delta_eur"] / 1e6).round(2)
        spot["Club Display"] = spot.apply(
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
            spot[cols].rename(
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
    else:
        st.info("No potentially undervalued players flagged.")

    render_caveat_footer("general")


if __name__ == "__main__":
    main()
