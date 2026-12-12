"""
app/pages/03_Similar_Players.py
==============================
Similar Players Page (Release 1 — Prompt 12b).
Target player -> Cosine Similarity neighbors (same position default or cross-position),
radar overlay, and exact 3 Closest vs 3 Most Differing standardized feature deltas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.charts import chart_radar_comparison  # noqa: E402
from app.components.ui import (  # noqa: E402
    cached_platform_kpis,
    cached_product_features,
    cached_scouting_catalog,
    confidence_badge,
    get_services,
    provenance_tag,
    render_caveat_footer,
    render_sidebar_header,
)

st.set_page_config(page_title="Similar Players — PL Recruitment", page_icon="🧭", layout="wide")


def main() -> None:
    render_sidebar_header()
    kpis = cached_platform_kpis()
    services = get_services()
    sim_svc = services["similarity"]

    st.title("🧭 Statistically Similar Players Explorer")
    st.markdown(
        f"{provenance_tag('Model')} Cosine similarity on z-scored position features (>= 90% coverage, complete-case) | "
        f"{provenance_tag('Derived')} Standardized feature differences (σ)",
        unsafe_allow_html=True,
    )

    catalog = cached_scouting_catalog(
        kpis.get("valuation_model_version", "val_xgb_v1.0"),
        kpis.get("config_version", "v1.0"),
    )
    features_df = cached_product_features(kpis.get("config_version", "v1.0"))

    qualified = catalog[catalog["minutes_total"].fillna(0) >= 450].copy()
    if qualified.empty:
        st.error("No qualified outfield players available.")
        return

    c1, c2, c3 = st.columns([3, 1, 1])
    options = {
        f"{r['full_name']} ({r['primary_position']} — {r['primary_club_name']})": int(
            r["player_id"]
        )
        for _, r in qualified.iterrows()
    }
    default_key = next((k for k in options if "Bukayo Saka" in k), list(options.keys())[0])
    anchor_label = c1.selectbox(
        "Anchor Target Player", list(options.keys()), index=list(options.keys()).index(default_key)
    )
    anchor_pid = options[anchor_label]
    scope = c2.radio("Pool Scope", ["Same Primary Position", "Cross-Position"], index=0)
    top_n = c3.slider("Top N Neighbors", min_value=5, max_value=25, value=10, step=5)

    same_pos = scope == "Same Primary Position"
    result = sim_svc.find_similar_with_explanations(
        features_df=features_df,
        anchor_player_id=anchor_pid,
        same_position_only=same_pos,
        top_n=top_n,
    )

    if result["status"] != "ok":
        st.warning(
            f"Insufficient data for similarity: `{result['status']}` (player lacks complete >=90%-coverage feature vector)."
        )
        render_caveat_footer("similarity")
        return

    neighbors = result["neighbors"]
    cat_lookup = catalog.set_index("player_id").to_dict("index")

    table_rows = []
    for nb in neighbors:
        meta = cat_lookup.get(nb["player_id"], {})
        cl3 = ", ".join([f"{c['feature']} ({c['abs_diff']:.2f}σ)" for c in nb["closest_features"]])
        df3 = ", ".join(
            [f"{c['feature']} ({c['abs_diff']:.2f}σ)" for c in nb["differing_features"]]
        )
        club_disp = (
            f"{nb['club_name']} ({meta['also_played_for']})"
            if meta.get("also_played_for")
            else nb["club_name"]
        )
        table_rows.append(
            {
                "Rank": nb["rank"],
                "Player": nb["full_name"],
                "Pos": nb["primary_position"],
                "Club": club_disp,
                "League": nb["league_name"],
                "Mins": nb["minutes"],
                "Similarity": round(nb["similarity_score"] * 100.0, 1),
                "Perf Score": meta.get("performance_score"),
                "Est Value (€M)": (
                    round(float(meta["model_value_eur"]) / 1e6, 2)
                    if pd.notna(meta.get("model_value_eur"))
                    else None
                ),
                "Confidence": confidence_badge(meta.get("confidence_level")),
                "3 Closest Features": cl3,
                "3 Most Differing Features": df3,
            }
        )

    st.subheader(f"Top {len(table_rows)} Statistical Matches")
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Interactive Side-by-Side Radar Overlay
    st.markdown("---")
    st.subheader("Side-by-Side Percentile Radar Comparison")
    comp_choices = {
        f"#{nb['rank']} {nb['full_name']} ({nb['similarity_score']*100:.1f}%)": nb
        for nb in neighbors
    }
    sel_comp = st.selectbox("Compare Anchor Against Neighbor", list(comp_choices.keys()))
    comp_nb = comp_choices[sel_comp]

    anchor_pct_raw = cat_lookup.get(anchor_pid, {}).get("percentiles_json") or {}
    comp_pct_raw = cat_lookup.get(comp_nb["player_id"], {}).get("percentiles_json") or {}

    anchor_pooled = {k: v.get("pooled") for k, v in anchor_pct_raw.items() if isinstance(v, dict)}
    comp_pooled = {k: v.get("pooled") for k, v in comp_pct_raw.items() if isinstance(v, dict)}

    c_rad, c_exp = st.columns([3, 2])
    with c_rad:
        anchor_name = cat_lookup.get(anchor_pid, {}).get("full_name", "Anchor")
        st.plotly_chart(
            chart_radar_comparison(anchor_name, anchor_pooled, comp_nb["full_name"], comp_pooled),
            use_container_width=True,
        )
    with c_exp:
        st.markdown(f"**Pairwise Feature Delta Analysis (`{comp_nb['full_name']}`):**")
        st.markdown("**3 Closest Attributes (smallest σ difference):**")
        for c in comp_nb["closest_features"]:
            st.markdown(
                f"- `{c['feature']}`: Δ = **{c['abs_diff']:.2f}σ** (Anchor {c['anchor_z']:+.2f}σ vs Match {c['candidate_z']:+.2f}σ)"
            )
        st.markdown("**3 Most Differing Attributes (largest σ difference):**")
        for c in comp_nb["differing_features"]:
            st.markdown(
                f"- `{c['feature']}`: Δ = **{c['abs_diff']:.2f}σ** (Anchor {c['anchor_z']:+.2f}σ vs Match {c['candidate_z']:+.2f}σ)"
            )

    render_caveat_footer("similarity")


if __name__ == "__main__":
    main()
