"""
app/pages/07_Transfer_Simulator.py
================================
Transfer Package Simulator Page (Release 2 — Prompt 16 / P10).
Interactive what-if workbench to build a custom package of signings, track budget,
positions filled, average age/performance, and compute "Projected squad metric
improvement" (before vs after position strength deltas per Section 10.10).
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.ui import (  # noqa: E402
    cached_platform_kpis,
    cached_prepared_pool,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)
from src.services.optimization_service import OptimizationService  # noqa: E402

st.set_page_config(page_title="Transfer Simulator — PL Recruitment", page_icon="🧪", layout="wide")


@st.cache_resource
def get_opt_service() -> OptimizationService:
    return OptimizationService()


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    squad_svc = services["squad"]
    rec_svc = services["recruitment"]
    opt_svc = get_opt_service()

    st.title("🧪 Transfer Window Package Simulator (Release 2)")
    st.markdown(
        f"{provenance_tag('Derived')} Projected squad metric improvement (Before vs After position strengths) | "
        f"{provenance_tag('Model')} Recruitment scores & acquisition cost proxies",
        unsafe_allow_html=True,
    )

    pl_clubs = squad_svc.get_pl_clubs_list()
    club_map = {c["club_name"]: int(c["club_id"]) for c in pl_clubs}
    def_idx = list(club_map.keys()).index("Arsenal FC") if "Arsenal FC" in club_map else 0

    c1, c2 = st.columns([2, 1])
    sel_club = c1.selectbox("Select Premier League Club", list(club_map.keys()), index=def_idx)
    club_id = club_map[sel_club]
    budget_m = c2.number_input(
        "Scenario Budget (€M)", min_value=5.0, max_value=500.0, value=120.0, step=10.0
    )

    pool = cached_prepared_pool(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )
    ranked = rec_svc.run_shortlist(
        prepared_pool=pool,
        target_club_id=club_id,
        min_minutes=450,
        exclude_low_confidence=True,
        top_n=250,
    )

    if ranked.empty:
        st.warning("No eligible candidates available.")
        return

    cand_options = {
        f"{r['full_name']} ({r['primary_position']}, {r['current_club']} — €{r['acquisition_cost_eur']/1e6:.1f}M | Score {r['overall_score']:.1f})": int(
            r["candidate_player_id"]
        )
        for _, r in ranked.iterrows()
    }
    default_picks = list(cand_options.keys())[:2]
    sel_labels = st.multiselect(
        "Build Transfer Package (Add / Remove Signings)",
        list(cand_options.keys()),
        default=default_picks,
    )
    sel_pids = [cand_options[lbl] for lbl in sel_labels]
    pkg_df = ranked[ranked["candidate_player_id"].isin(sel_pids)].copy()

    sim = opt_svc.simulate_custom_package(
        target_club_id=club_id,
        selected_candidates_df=pkg_df,
        budget_eur=budget_m * 1e6,
    )

    # Top Package KPIs
    st.markdown("---")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Signings Selected", f"{sim['n_signings']}")
    m2.metric("Total Package Cost", f"€{sim['total_cost_eur']/1e6:.2f}M")
    rem = sim["remaining_budget_eur"]
    m3.metric(
        "Remaining Budget",
        f"€{rem/1e6:.2f}M" if rem is not None else "N/A",
        delta="Over budget!" if (rem is not None and rem < 0) else None,
        delta_color="inverse" if (rem is not None and rem < 0) else "normal",
    )
    m4.metric(
        "Avg Incoming Age", f"{sim['avg_incoming_age']} yrs" if sim["avg_incoming_age"] else "N/A"
    )
    m5.metric(
        "Avg Incoming Perf",
        f"{sim['avg_incoming_performance']}/100" if sim["avg_incoming_performance"] else "N/A",
    )
    imp = sim["projected_squad_metric_improvement"]
    m6.metric(
        "Projected Squad Metric Improvement",
        f"{imp:+.2f}" if imp is not None else "0.00",
        delta=f"{sim['squad_strength_before']} -> {sim['squad_strength_after']}",
    )

    st.caption(
        "**Scenario Analysis Framing (§10.10):** Projected squad metric improvement compares slot-weighted 2024-25 "
        "position strengths before vs. after adding the selected players. It is a deterministic scenario metric, "
        "not a prediction of real-world league finish or points."
    )

    # Selected Package Table & Position Deltas
    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.subheader("Projected Position Strength Deltas (Before vs After)")
        d_df = sim["position_deltas_df"]
        melt_df = d_df.melt(
            id_vars=["position", "signings_added", "projected_delta"],
            value_vars=["strength_before", "strength_after"],
            var_name="State",
            value_name="Position Strength",
        ).dropna(subset=["Position Strength"])
        melt_df["State"] = melt_df["State"].map(
            {"strength_before": "Before Signings", "strength_after": "After Signings"}
        )
        if not melt_df.empty:
            fig = px.bar(
                melt_df,
                x="position",
                y="Position Strength",
                color="State",
                barmode="group",
                color_discrete_map={"Before Signings": "#94a3b8", "After Signings": "#2563eb"},
                range_y=[0, 105],
            )
            fig.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Selected Package Details")
        if pkg_df.empty:
            st.info("No candidates selected yet.")
        else:
            p_disp = pkg_df.copy()
            p_disp["Cost (€M)"] = (p_disp["acquisition_cost_eur"] / 1e6).round(2)
            p_disp["Confidence"] = p_disp["confidence_level"].map(confidence_badge)
            st.dataframe(
                p_disp[
                    [
                        "full_name",
                        "primary_position",
                        "current_club",
                        "age_at_snapshot",
                        "Cost (€M)",
                        "overall_score",
                        "Confidence",
                    ]
                ].rename(
                    columns={
                        "full_name": "Player",
                        "primary_position": "Pos",
                        "current_club": "Club",
                        "age_at_snapshot": "Age",
                        "overall_score": "Rec Score",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        st.dataframe(
            d_df.rename(
                columns={
                    "position": "Pos",
                    "starter_slots": "Slots",
                    "signings_added": "Added",
                    "strength_before": "Before",
                    "strength_after": "After",
                    "projected_delta": "Delta",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    render_caveat_footer("recruitment")


if __name__ == "__main__":
    main()
