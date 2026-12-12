"""
app/components/ui.py
====================
Shared UI helpers, cached service factories, confidence badges, provenance tags,
and Section 19 caveat footers for the Streamlit dashboard.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.data_service import DataService  # noqa: E402
from src.services.player_service import PlayerService  # noqa: E402
from src.services.recruitment_service import RecruitmentService  # noqa: E402
from src.services.similarity_service import SimilarityService  # noqa: E402
from src.services.squad_service import SquadService  # noqa: E402
from src.services.valuation_service import ValuationService  # noqa: E402


@st.cache_resource
def get_services() -> dict[str, Any]:
    """Initialize and cache singleton service instances."""
    return {
        "data": DataService(),
        "squad": SquadService(),
        "player": PlayerService(),
        "similarity": SimilarityService(),
        "valuation": ValuationService(),
        "recruitment": RecruitmentService(),
    }


@st.cache_data(ttl=3600)
def cached_platform_kpis() -> dict[str, Any]:
    return get_services()["data"].get_platform_kpis()


@st.cache_data(ttl=3600)
def cached_scouting_catalog(_model_ver: str, _cfg_ver: str):
    return get_services()["player"].get_scouting_catalog()


@st.cache_data(ttl=3600)
def cached_prepared_pool(_model_ver: str, _cfg_ver: str):
    return get_services()["recruitment"].load_prepared_candidate_pool()


@st.cache_data(ttl=3600)
def cached_product_features(_cfg_ver: str):
    return get_services()["similarity"].build_product_features_df()


def confidence_badge(tier: Any) -> str:
    if not isinstance(tier, str) or not tier.strip():
        return "🔴 Low"
    t = tier.strip().lower()
    if t == "high":
        return "🟢 High"
    if t == "medium":
        return "🟡 Medium"
    return "🔴 Low"


def provenance_tag(tag: str) -> str:
    """Format standardized Section 20 Rule 10 provenance label."""
    colors = {
        "Observed": "#0f766e",
        "Derived": "#1d4ed8",
        "Model": "#7c3aed",
        "Optimization": "#b45309",
    }
    bg = colors.get(tag, "#475569")
    return (
        f"<span style='background-color:{bg};color:white;padding:2px 7px;"
        f"border-radius:4px;font-size:0.75rem;font-weight:600;margin-right:4px;'>"
        f"{tag}</span>"
    )


def render_sidebar_header() -> dict[str, Any]:
    """Render shared sidebar branding, product season badge, model info, and cache reset."""
    kpis = cached_platform_kpis()
    with st.sidebar:
        st.markdown("### ⚽ PL Recruitment Intelligence")
        st.caption(
            f"Product Season: **{kpis.get('product_season', '2024-25')}** | "
            f"Config: `{kpis.get('config_version', 'v1.0')}`"
        )
        st.caption(
            f"Valuation: `{kpis.get('valuation_model_version', 'N/A')}`\n\n"
            f"Similarity: `{kpis.get('similarity_model_version', 'N/A')}`\n\n"
            f"Clustering: `{kpis.get('clustering_model_version', 'N/A')}`"
        )
        st.markdown("---")
        st.markdown(
            "**Data Provenance Key:**\n"
            "- **Observed**: Raw stats / Transfermarkt records\n"
            "- **Derived**: Per-90 rates, percentiles, squad needs\n"
            "- **Model**: ML valuations, clusters, similarity"
        )
        if st.button("🔄 Refresh Cached Data", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
    return kpis


def render_caveat_footer(topic: str = "general") -> None:
    """Render Section 19 mandatory football-analytics caveats."""
    st.markdown("---")
    caveats = {
        "valuation": (
            "**Analytical Caveat (§19):** Model valuations represent *estimated values at the "
            "2024-25 season snapshot date (2025-06-01)* from observable performance & context features, "
            "**not guaranteed transfer fees**. Flags denote *potentially undervalued according to the model* "
            "and do not account for unmeasured factors (injuries, contract length, release clauses, club finances)."
        ),
        "similarity": (
            "**Analytical Caveat (§19):** Cosine similarity measures statistical proximity across standardized "
            "per-90 metrics and does **not** guarantee identical playing style, tactical role, or immediate system fit."
        ),
        "recruitment": (
            "**Analytical Caveat (§19):** Acquisition cost proxies reflect latest available Transfermarkt market "
            "values multiplied by configured fee premium and are **not binding asking prices**. Low-confidence "
            "and low-sample players are excluded from default shortlists."
        ),
        "squad": (
            "**Analytical Caveat (§19):** Squad strengths and recruitment priorities are derived from 2024-25 "
            "product-season appearances and stats. Positions lacking scored outfield players (including goalkeepers "
            "in Release 1 and promoted-club Championship rosters) are flagged as **Insufficient data** rather than weak."
        ),
        "general": (
            "**Scope Note:** Built on 2024-25 Top-5 European league stats and squad memberships; "
            "all figures carry Observed, Derived, or Model provenance and confidence tiers."
        ),
    }
    st.caption(caveats.get(topic, caveats["general"]))
