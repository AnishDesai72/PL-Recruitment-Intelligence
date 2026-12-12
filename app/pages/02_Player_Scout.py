"""
app/pages/02_Player_Scout.py
============================
Player Scout Page (Release 1 — Prompt 12b).
Multi-filter scouting search + full player profile: identity, multi-club stints,
observed counting stats, pooled & league-relative percentiles, archetype cluster,
estimated value at snapshot vs Transfermarkt reference, confidence badge & completeness.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import chart_player_percentiles  # noqa: E402
from app.components.ui import (  # noqa: E402
    cached_platform_kpis,
    cached_scouting_catalog,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(page_title="Player Scout — PL Recruitment", page_icon="🔍", layout="wide")


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    player_svc = services["player"]
    val_svc = services["valuation"]

    st.title("🔍 Player Scout & Analytical Profile")
    st.markdown(
        f"{provenance_tag('Observed')} Club stints, minutes, goals, assists, transfers | "
        f"{provenance_tag('Derived')} Performance scores & percentiles | "
        f"{provenance_tag('Model')} Valuation estimate & K-Means archetype",
        unsafe_allow_html=True,
    )

    catalog = cached_scouting_catalog(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )
    if catalog.empty:
        st.error("Scouting catalog is empty.")
        return

    # Search & Filter Controls
    with st.expander("Filter Scouting Universe (2024-25 Big-5 Product Season)", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        search_q = f1.text_input("Player Name", placeholder="e.g. Saka, Isak, Wirtz...")
        all_pos = sorted(catalog["primary_position"].dropna().unique().tolist())
        sel_pos = f2.multiselect("Primary Position", all_pos, default=[])
        all_leagues = sorted(catalog["primary_league_name"].dropna().unique().tolist())
        sel_leagues = f3.multiselect("League", all_leagues, default=[])
        sel_conf = f4.multiselect(
            "Confidence Tier", ["high", "medium", "low"], default=["high", "medium"]
        )

        f5, f6, f7 = st.columns(3)
        min_mins = f5.slider("Minimum Minutes", min_value=0, max_value=3000, value=450, step=90)
        age_rng = f6.slider(
            "Age at Snapshot (2025-06-01)", min_value=16, max_value=42, value=(17, 34)
        )
        min_perf = f7.slider("Min Performance Score", min_value=0, max_value=95, value=0, step=5)

    filtered = player_svc.filter_catalog(
        catalog,
        search_text=search_q,
        positions=sel_pos,
        leagues=sel_leagues,
        min_minutes=min_mins,
        age_range=age_rng,
        min_performance=float(min_perf),
        confidence_tiers=sel_conf,
    )

    st.subheader(f"Matching Players ({len(filtered):,})")
    if filtered.empty:
        st.info("No players match your active filters. Try relaxing minutes or confidence tier.")
        return

    disp = filtered.head(150).copy()
    disp["Confidence"] = disp["confidence_level"].map(confidence_badge)
    disp["Club Display"] = disp.apply(
        lambda r: (
            f"{r['primary_club_name']} ({r['also_played_for']})"
            if r["also_played_for"]
            else r["primary_club_name"]
        ),
        axis=1,
    )
    disp["Est Value (€M)"] = disp["model_value_eur"].apply(
        lambda v: round(float(v) / 1e6, 2) if pd.notna(v) else None
    )
    disp["TM Ref (€M)"] = disp["reference_value_eur"].apply(
        lambda v: round(float(v) / 1e6, 2) if pd.notna(v) else None
    )
    cols = [
        "full_name",
        "primary_position",
        "Club Display",
        "primary_league_name",
        "age_at_snapshot",
        "minutes_total",
        "performance_score",
        "cluster_name",
        "Est Value (€M)",
        "TM Ref (€M)",
        "Confidence",
    ]
    st.dataframe(
        disp[cols].rename(
            columns={
                "full_name": "Player",
                "primary_position": "Pos",
                "primary_league_name": "League",
                "age_at_snapshot": "Age",
                "minutes_total": "Minutes",
                "performance_score": "Perf Score",
                "cluster_name": "Archetype",
            }
        ),
        use_container_width=True,
        hide_index=True,
        height=260,
    )

    # Player Profile Selector
    st.markdown("---")
    options = {
        f"{r['full_name']} — {r['primary_position']} | {r['primary_club_name']}": int(
            r["player_id"]
        )
        for _, r in filtered.head(200).iterrows()
    }
    selected_label = st.selectbox("Inspect Full Scouting Profile", list(options.keys()))
    sel_pid = options[selected_label]
    profile = player_svc.get_player_profile(sel_pid)

    identity = profile["identity"] or {}
    summary = profile["summary"] or {}
    obs = profile["observed_totals"]
    stints = profile["stints"]

    st.header(f"{identity.get('full_name', 'Player')}")
    club_line = f"**{summary.get('primary_club_name', 'N/A')}** ({summary.get('primary_league_name', 'N/A')})"
    if summary.get("also_played_for"):
        club_line += f" — _{summary['also_played_for']}_"
    st.markdown(
        f"{club_line} | Position: **{identity.get('primary_position')}** "
        f"(Secondary: {identity.get('secondary_position') or 'None'}) | "
        f"Age: **{summary.get('age_at_snapshot', 'N/A')}** | "
        f"Nationality: **{identity.get('nationality', 'N/A')}** | "
        f"Foot: **{identity.get('preferred_foot') or 'N/A'}** | "
        f"Confidence: **{confidence_badge(summary.get('confidence_level'))}** "
        f"(Completeness: {float(summary.get('data_completeness_score') or 0)*100:.0f}%)"
    )
    if summary.get("is_low_sample"):
        st.warning(
            "⚠️ **Low-sample player (< 450 minutes).** Percentiles and scores are shown with Low confidence and excluded from rankings."
        )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric(
        "Performance Score (Derived)",
        (
            f"{summary['performance_score']:.1f}/100"
            if pd.notna(summary.get("performance_score"))
            else "Insufficient data"
        ),
    )
    m2.metric(
        "League-Relative Score",
        (
            f"{summary['league_relative_score']:.1f}/100"
            if pd.notna(summary.get("league_relative_score"))
            else "Insufficient data"
        ),
    )
    m3.metric("Archetype (Model)", summary.get("cluster_name") or "Insufficient data")
    m4.metric("Matches / Mins (Observed)", f"{obs['matches_played']} / {obs['minutes_played']:,}")
    m5.metric("Goals / Assists (Observed)", f"{obs['goals']}G / {obs['assists']}A")
    est_val = summary.get("model_value_eur")
    ref_val = summary.get("reference_value_eur")
    delta_pct = summary.get("value_delta_pct")
    m6.metric(
        "Model Value (Snapshot)",
        f"€{float(est_val)/1e6:.2f}M" if pd.notna(est_val) else "Insufficient data",
        delta=f"{float(delta_pct):+.1f}% vs TM" if pd.notna(delta_pct) else None,
    )

    if pd.notna(est_val):
        rel_msg = val_svc.get_value_bucket_reliability(ref_val)
        st.caption(
            f"**Valuation Reliability:** {rel_msg} | TM Snapshot Value ({summary.get('reference_value_date', 'N/A')}): €{float(ref_val)/1e6:.2f}M"
            if pd.notna(ref_val)
            else f"**Valuation Reliability:** {rel_msg} | No qualifying Transfermarkt snapshot value."
        )

    col_p, col_h = st.columns([3, 2])
    with col_p:
        st.subheader("Position Percentile Profile (Big-5 Pooled vs League-Relative)")
        pct_json = profile["percentiles"]
        if isinstance(pct_json, dict) and pct_json:
            st.plotly_chart(chart_player_percentiles(pct_json), use_container_width=True)
        else:
            st.info("Insufficient data for percentile chart.")

    with col_h:
        st.subheader("2024-25 Club Stints (Observed)")
        if stints:
            st_df = pd.DataFrame(stints)[
                ["club_name", "league_name", "is_primary_club", "sm_minutes", "goals", "assists"]
            ].rename(
                columns={
                    "club_name": "Club",
                    "league_name": "League",
                    "is_primary_club": "Primary",
                    "sm_minutes": "TM Mins",
                    "goals": "Goals",
                    "assists": "Assists",
                }
            )
            st.dataframe(st_df, use_container_width=True, hide_index=True)

        st.subheader("Recent Transfers (Observed)")
        transfers = profile["transfers"]
        if transfers:
            t_df = pd.DataFrame(transfers[:8])[
                [
                    "transfer_date",
                    "season",
                    "from_club_name_raw",
                    "to_club_name_raw",
                    "transfer_fee_eur",
                    "transfer_type",
                ]
            ].copy()
            t_df["Fee (€M)"] = t_df["transfer_fee_eur"].apply(
                lambda v: f"€{float(v)/1e6:.1f}M" if pd.notna(v) else "Undisclosed / Free"
            )
            st.dataframe(
                t_df[
                    [
                        "transfer_date",
                        "season",
                        "from_club_name_raw",
                        "to_club_name_raw",
                        "Fee (€M)",
                        "transfer_type",
                    ]
                ].rename(
                    columns={
                        "transfer_date": "Date",
                        "season": "Season",
                        "from_club_name_raw": "From",
                        "to_club_name_raw": "To",
                        "transfer_type": "Type",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No recorded transfers in dataset.")

    render_caveat_footer("valuation")


if __name__ == "__main__":
    main()
