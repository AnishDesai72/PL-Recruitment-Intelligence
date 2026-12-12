"""
app/pages/05_Recruitment.py
===========================
Recruitment Shortlisting & CP-SAT Optimization Page (Release 1 + Release 2).
Tab 1: Shortlist Ranking with decomposable component breakdown (R1).
Tab 2: Optimize — OR-Tools CP-SAT budget-constrained package solver with K=3
       alternatives and projected squad improvement (R2 — Prompt 15).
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
    cached_prepared_pool,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)
from src.services.optimization_service import OptimizationService  # noqa: E402

st.set_page_config(page_title="Recruitment — PL Recruitment", page_icon="🎯", layout="wide")


@st.cache_resource
def get_optimization_service() -> OptimizationService:
    return OptimizationService()


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    rec_svc = services["recruitment"]
    squad_svc = services["squad"]
    opt_svc = get_optimization_service()

    st.title("🎯 Candidate Shortlisting & Transfer Budget Optimizer")
    st.markdown(
        f"{provenance_tag('Derived')} Performance, Value, Need & Age Fit (renormalized weights) | "
        f"{provenance_tag('Model')} Model valuations & Cosine Similarity | "
        f"{provenance_tag('Optimization')} OR-Tools CP-SAT multi-signing optimizer (Release 2)",
        unsafe_allow_html=True,
    )

    pl_clubs = squad_svc.get_pl_clubs_list()
    if not pl_clubs:
        st.error("No Premier League clubs loaded.")
        return

    pool = cached_prepared_pool(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )

    club_map = {c["club_name"]: int(c["club_id"]) for c in pl_clubs}
    def_idx = list(club_map.keys()).index("Arsenal FC") if "Arsenal FC" in club_map else 0
    sel_club = st.selectbox("Client Premier League Club", list(club_map.keys()), index=def_idx)
    target_cid = club_map[sel_club]

    tab_shortlist, tab_opt = st.tabs(
        ["Ranked Candidate Shortlist", "Optimize Transfer Budget (CP-SAT)"]
    )

    with tab_shortlist:
        with st.expander("Shortlisting Constraints & Target Criteria", expanded=True):
            c2, c3, c4 = st.columns(3)
            pos_choices = ["CB", "FB", "DM", "CM", "AM", "W", "ST"]
            sel_pos = c2.multiselect("Target Positions (empty = all)", pos_choices, default=[])
            budget_m = c3.number_input(
                "Max Cost Proxy per Player (€M)",
                min_value=1.0,
                max_value=200.0,
                value=60.0,
                step=5.0,
            )
            top_n = c4.slider("Shortlist Size", min_value=5, max_value=50, value=20, step=5)

            c5, c6, c7, c8 = st.columns(4)
            age_rng = c5.slider("Preferred Age Band", min_value=16, max_value=38, value=(18, 28))
            min_mins = c6.slider(
                "Min 2024-25 Minutes", min_value=450, max_value=2700, value=900, step=90
            )
            min_perf = c7.slider(
                "Min Performance Score", min_value=0, max_value=90, value=50, step=5
            )

            ref_opts = {"None (Omit Similarity)": None}
            for _, r in pool.sort_values("performance_score", ascending=False).head(300).iterrows():
                ref_opts[
                    f"{r['full_name']} ({r['primary_position']} — {r['primary_club_name']})"
                ] = int(r["player_id"])
            sel_ref_label = c8.selectbox(
                "Optional Reference Player", list(ref_opts.keys()), index=0
            )
            ref_pid = ref_opts[sel_ref_label]

            excl_low = st.checkbox("Exclude Low-Confidence Players (Recommended)", value=True)

        shortlist = rec_svc.run_shortlist(
            prepared_pool=pool,
            target_club_id=target_cid,
            target_positions=sel_pos or None,
            budget_eur=budget_m * 1e6,
            age_min=float(age_rng[0]),
            age_max=float(age_rng[1]),
            min_minutes=min_mins,
            min_performance=float(min_perf),
            exclude_low_confidence=excl_low,
            reference_player_id=ref_pid,
            top_n=top_n,
        )

        if shortlist.empty:
            st.warning(
                "No candidates match all constraints. Try increasing budget or relaxing performance/minutes filters."
            )
        else:
            eff_w = shortlist.iloc[0]["weights_json"]
            w_summary = " · ".join(
                [f"**{k.replace('_', ' ').title()}** {v*100:.1f}%" for k, v in eff_w.items()]
            )
            st.info(f"**Effective Renormalized Weights Applied:** {w_summary}")

            disp = shortlist.copy()
            disp["Confidence"] = disp["confidence_level"].map(confidence_badge)
            disp["Cost (€M)"] = (disp["acquisition_cost_eur"] / 1e6).round(2)
            disp["Est Value (€M)"] = (disp["model_value_eur"] / 1e6).round(2)
            disp["Club Display"] = disp.apply(
                lambda r: (
                    f"{r['current_club']} ({r['also_played_for']})"
                    if r["also_played_for"]
                    else r["current_club"]
                ),
                axis=1,
            )
            cols = [
                "full_name",
                "primary_position",
                "Club Display",
                "current_league",
                "age_at_snapshot",
                "minutes_total",
                "Cost (€M)",
                "Est Value (€M)",
                "overall_score",
                "performance_score",
                "value_score",
                "need_score",
                "age_fit_score",
                "Confidence",
                "breakdown",
            ]
            if ref_pid is not None:
                cols.insert(cols.index("Confidence"), "similarity_score")

            st.subheader(f"Top {len(disp)} Recruitment Candidates for {sel_club}")
            st.dataframe(
                disp[cols].rename(
                    columns={
                        "full_name": "Candidate",
                        "primary_position": "Pos",
                        "current_league": "League",
                        "age_at_snapshot": "Age",
                        "minutes_total": "Mins",
                        "overall_score": "Overall",
                        "performance_score": "Perf",
                        "value_score": "Value",
                        "need_score": "Need",
                        "age_fit_score": "Age Fit",
                        "similarity_score": "Similarity",
                        "breakdown": "Score Decomposition",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            top10 = shortlist.head(10).copy()
            contrib_rows = []
            for _, r in top10.iterrows():
                w = r["weights_json"]
                for comp_key, col_name, label in [
                    ("performance", "performance_score", "Performance"),
                    ("value", "value_score", "Value"),
                    ("need", "need_score", "Position Need"),
                    ("age", "age_fit_score", "Age Fit"),
                    ("similarity", "similarity_score", "Similarity"),
                ]:
                    if comp_key in w and pd.notna(r[col_name]):
                        contrib_rows.append(
                            {
                                "Candidate": r["full_name"],
                                "Component": label,
                                "Weighted Points": round(
                                    float(r[col_name]) * float(w[comp_key]), 2
                                ),
                            }
                        )
            if contrib_rows:
                fig_comp = px.bar(
                    pd.DataFrame(contrib_rows),
                    x="Weighted Points",
                    y="Candidate",
                    color="Component",
                    orientation="h",
                    category_orders={"Candidate": list(reversed(top10["full_name"].tolist()))},
                )
                fig_comp.update_layout(
                    height=380, xaxis=dict(range=[0, 100]), margin=dict(l=20, r=20, t=20, b=20)
                )
                st.plotly_chart(fig_comp, use_container_width=True)

            csv_bytes = disp[cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Shortlist CSV",
                data=csv_bytes,
                file_name=f"shortlist_{sel_club.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )

    with tab_opt:
        st.subheader(f"CP-SAT Budget-Constrained Transfer Optimizer for {sel_club}")
        st.caption(
            "Solves exact binary integer programming (OR-Tools CP-SAT, deterministic seed=42, single worker) "
            "to select up to K distinct alternative signing packages maximizing total recruitment score under budget."
        )

        o1, o2, o3, o4 = st.columns(4)
        opt_budget_m = o1.number_input(
            "Total Transfer Budget (€M)", min_value=0.0, max_value=400.0, value=90.0, step=5.0
        )
        max_signings = o2.slider("Max Signings", min_value=1, max_value=6, value=3)
        opt_age_rng = o3.slider(
            "Age Window", min_value=17, max_value=36, value=(18, 28), key="opt_age"
        )
        n_alts = o4.slider("Alternative Plans (K)", min_value=1, max_value=5, value=3)

        st.markdown("**Position Requirements (Min–Max per Position):**")
        p_cols = st.columns(7)
        pos_list = ["CB", "FB", "DM", "CM", "AM", "W", "ST"]
        pos_bounds: dict[str, tuple[int, int]] = {}
        for idx, p in enumerate(pos_list):
            default_max = 1 if p in ("ST", "CB", "W") else 0
            max_v = p_cols[idx].number_input(
                f"Max {p}", min_value=0, max_value=4, value=default_max, key=f"max_{p}"
            )
            min_v = p_cols[idx].number_input(
                f"Min {p}", min_value=0, max_value=int(max_v), value=0, key=f"min_{p}"
            )
            pos_bounds[p] = (int(min_v), int(max_v))

        if st.button("🚀 Run CP-SAT Optimizer", type="primary"):
            res = opt_svc.run_and_persist_optimization(
                prepared_pool=pool,
                target_club_id=target_cid,
                budget_eur=opt_budget_m * 1e6,
                max_players=max_signings,
                position_bounds=pos_bounds,
                age_min=float(opt_age_rng[0]),
                age_max=float(opt_age_rng[1]),
                min_minutes=900,
                min_performance=50.0,
                num_alternatives=n_alts,
                persist_run=True,
            )
            outcome = res["outcome"]
            sims = res["simulations"]

            if outcome.status == "INFEASIBLE" or not outcome.plans:
                st.error(f"**Solver Status: INFEASIBLE** — {outcome.infeasible_reason}")
                if outcome.min_feasible_budget_eur is not None:
                    st.info(
                        f"💡 **Minimum Feasible Budget Hint:** At least **€{outcome.min_feasible_budget_eur/1e6:.2f}M** is required to satisfy your position bounds."
                    )
            else:
                st.success(
                    f"Solved `{outcome.status}` (Run ID #{res['run_id']}) — Generated **{len(outcome.plans)}** distinct package(s) from {res['eligible_count']} eligible candidates."
                )
                plan_tabs = st.tabs(
                    [f"Plan {p.plan_number} ({p.solver_status})" for p in outcome.plans]
                )
                for pt, plan in zip(plan_tabs, outcome.plans):
                    with pt:
                        sim = sims.get(plan.plan_number, {})
                        pm1, pm2, pm3, pm4, pm5 = st.columns(5)
                        pm1.metric("Total Spend (€M)", f"€{plan.total_cost_eur/1e6:.2f}M")
                        pm2.metric("Remaining Budget", f"€{plan.remaining_budget_eur/1e6:.2f}M")
                        pm3.metric("Total Score Objective", f"{plan.objective_value:.1f}")
                        pm4.metric("Avg Candidate Score", f"{plan.average_overall_score:.1f}/100")
                        delta_imp = sim.get("projected_squad_metric_improvement")
                        pm5.metric(
                            "Projected Squad Improvement",
                            f"{delta_imp:+.2f}" if delta_imp is not None else "N/A",
                        )

                        p_df = pd.DataFrame(plan.players)
                        if not p_df.empty:
                            p_df["Cost (€M)"] = (p_df["acquisition_cost_eur"] / 1e6).round(2)
                            p_df["Est Value (€M)"] = (p_df["model_value_eur"] / 1e6).round(2)
                            p_df["Confidence"] = p_df["confidence_level"].map(confidence_badge)
                            st.dataframe(
                                p_df[
                                    [
                                        "full_name",
                                        "primary_position",
                                        "current_club",
                                        "age_at_snapshot",
                                        "Cost (€M)",
                                        "Est Value (€M)",
                                        "overall_score",
                                        "Confidence",
                                        "breakdown",
                                    ]
                                ].rename(
                                    columns={
                                        "full_name": "Player",
                                        "primary_position": "Pos",
                                        "current_club": "Club",
                                        "age_at_snapshot": "Age",
                                        "overall_score": "Score",
                                        "breakdown": "Decomposition",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )

    render_caveat_footer("recruitment")


if __name__ == "__main__":
    main()
