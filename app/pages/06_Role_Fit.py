"""
app/pages/06_Role_Fit.py
========================
Role Fit Page (Release 2 — Prompt 14 / P8).
Shows role availability (enabling only roles where every weighted feature meets
>= 90% coverage; disabling unsupported roles like Pressing Forward), role-fit rankings,
strongest/weakest attributes, and player role comparison across all enabled roles.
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
    cached_product_features,
    confidence_badge,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)
from src.services.role_fit_service import RoleFitService  # noqa: E402

st.set_page_config(page_title="Role Fit — PL Recruitment", page_icon="♟️", layout="wide")


@st.cache_resource
def get_role_fit_service() -> RoleFitService:
    return RoleFitService()


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    rf_svc = get_role_fit_service()
    features_df = cached_product_features(kpis.get("config_version", "v1.0"))

    st.title("♟️ Tactical Role Fit Evaluator (Release 2)")
    st.markdown(
        f"{provenance_tag('Derived')} Role fit scores (0–100) from config/roles.yaml percentiles | "
        f"Roles require >= 90% coverage on every weighted feature",
        unsafe_allow_html=True,
    )

    avail_map = rf_svc.get_role_availability(features_df)
    role_keys = list(avail_map.keys())
    labels = {
        k: f"{v.label} ({', '.join(v.positions)}) {'✅' if v.enabled else '🚫 Disabled'}"
        for k, v in avail_map.items()
    }

    # Role Coverage Overview Expander
    with st.expander("Role Feature Coverage & Availability Status", expanded=False):
        avail_rows = [
            {
                "Role": v.label,
                "Positions": ", ".join(v.positions),
                "Status": "Enabled" if v.enabled else "Disabled",
                "Reason / Min Coverage": v.disabled_reason
                or f"Min feature cov: {min(v.feature_coverage.values())*100:.1f}%",
            }
            for v in avail_map.values()
        ]
        st.dataframe(pd.DataFrame(avail_rows), use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns([3, 1, 1])
    sel_role = c1.selectbox("Select Role Profile", role_keys, format_func=lambda k: labels[k])
    min_mins = c2.slider("Min Minutes", min_value=450, max_value=2700, value=900, step=90)
    top_n = c3.slider("Top N Candidates", min_value=10, max_value=50, value=25, step=5)

    res = rf_svc.score_players_for_role(features_df, sel_role, min_minutes=min_mins)
    avail = res["availability"]
    scores_df = res["scores_df"]

    st.caption(f"**Role Definition:** {avail.description}")

    if not avail.enabled:
        st.error(
            f"**{avail.label}** is disabled because source data does not meet the 90% coverage threshold: "
            f"`{avail.disabled_reason}`. Role fit is never approximated."
        )
        render_caveat_footer("general")
        return

    if scores_df.empty:
        st.warning("No players meet the minimum minutes filter for this role.")
        return

    disp = scores_df.head(top_n).copy()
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

    cols = [
        "full_name",
        "primary_position",
        "Club Display",
        "primary_league_name",
        "age",
        "minutes",
        "role_fit_score",
        "strongest_attributes",
        "weakest_attributes",
        "Est Value (€M)",
        "Confidence",
    ]
    st.subheader(f"Top {len(disp)} Fits for {avail.label}")
    st.dataframe(
        disp[cols].rename(
            columns={
                "full_name": "Player",
                "primary_position": "Pos",
                "primary_league_name": "League",
                "age": "Age",
                "minutes": "Mins",
                "role_fit_score": "Role Fit",
                "strongest_attributes": "Strongest Attributes",
                "weakest_attributes": "Weakest Attributes",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Single-player attribute bar chart
    st.markdown("---")
    st.subheader("Inspect Player Attribute Fit Breakdown")
    p_opts = {
        f"{r['full_name']} ({r['primary_club_name']} — {r['role_fit_score']:.1f})": r
        for _, r in disp.iterrows()
    }
    sel_p_label = st.selectbox("Inspect Attribute Fit for Player", list(p_opts.keys()))
    p_row = p_opts[sel_p_label]
    attr_pcts = p_row["attribute_percentiles"]
    if attr_pcts:
        a_df = pd.DataFrame(
            [
                {"Attribute": k.replace("_", " ").title(), "Percentile": v}
                for k, v in attr_pcts.items()
            ]
        ).sort_values("Percentile")
        fig = px.bar(
            a_df,
            x="Percentile",
            y="Attribute",
            orientation="h",
            range_x=[0, 100],
            text="Percentile",
            color="Percentile",
            color_continuous_scale="Blues",
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        fig.update_layout(
            height=300, coloraxis_showscale=False, margin=dict(l=20, r=20, t=20, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    render_caveat_footer("general")


if __name__ == "__main__":
    main()
