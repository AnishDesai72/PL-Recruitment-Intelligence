"""
tests/test_services_and_ui.py
=============================
Integration tests for the Service Layer (P6), Architectural Hard-Rule Guards,
and headless Streamlit AppTest rendering of all Release 1 pages (Prompt 12/13).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.services.data_service import DataService
from src.services.player_service import PlayerService
from src.services.recruitment_service import RecruitmentService
from src.services.similarity_service import SimilarityService
from src.services.squad_service import SquadService
from src.services.valuation_service import ValuationService

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
SRC_DIR = PROJECT_ROOT / "src"


class TestArchitecturalHardRules:
    def test_no_llm_libraries_anywhere(self):
        """Hard Rule 1: Zero LLM/chatbot dependencies in src/ or app/."""
        forbidden_pkgs = {"openai", "anthropic", "langchain", "google.generativeai", "genai"}
        for folder in [SRC_DIR, APP_DIR]:
            for py_file in folder.rglob("*.py"):
                text_src = py_file.read_text(encoding="utf-8")
                tree = ast.parse(text_src)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            assert (
                                alias.name.split(".")[0] not in forbidden_pkgs
                            ), f"{py_file}: {alias.name}"
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        assert (
                            node.module.split(".")[0] not in forbidden_pkgs
                        ), f"{py_file}: {node.module}"

    def test_streamlit_pages_contain_no_sql_and_no_training(self):
        """Hard Rule 3: SQL lives only in src/db/; Streamlit pages contain no SQL and no training."""
        forbidden_imports = {"sqlalchemy", "psycopg", "psycopg2", "xgboost"}
        sql_pattern = re.compile(
            r"\b(SELECT\s+(\*|[a-z_]+\.[a-z_]+)\s+FROM|INSERT\s+INTO|UPDATE\s+recruitment|DELETE\s+FROM)\b",
            re.IGNORECASE,
        )

        for py_file in APP_DIR.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert (
                            alias.name.split(".")[0] not in forbidden_imports
                        ), f"{py_file} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert (
                        node.module.split(".")[0] not in forbidden_imports
                    ), f"{py_file} imports {node.module}"
            assert not sql_pattern.search(content), f"Potential raw SQL found in {py_file}"

    def test_streamlit_pages_never_show_validation_season(self):
        """Hard Rule 5: 2025-26 is validation-only and must never appear in UI code."""
        for py_file in APP_DIR.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert "2025-26" not in content, f"Validation season '2025-26' referenced in {py_file}"
            assert "2025/26" not in content, f"Validation season '2025/26' referenced in {py_file}"


class TestServicesIntegration:
    def test_data_and_squad_services(self):
        data_svc = DataService()
        kpis = data_svc.get_platform_kpis()
        assert kpis["product_season"] == "2024-25"
        assert kpis["pl_clubs"] >= 20
        assert kpis["scored_players"] >= 1500
        assert kpis["undervalued_count"] >= 100

        squad_svc = SquadService()
        clubs = squad_svc.get_pl_clubs_list()
        arsenal = next((c for c in clubs if "Arsenal" in c["club_name"]), clubs[0])
        overview = squad_svc.get_club_squad_overview(int(arsenal["club_id"]))
        assert overview["kpis"]["squad_size"] >= 20
        assert len(overview["needs_df"]) == 8
        # GK must be marked data_limited=True with 'Insufficient data'
        gk_row = overview["needs_df"][overview["needs_df"]["position"] == "GK"].iloc[0]
        assert bool(gk_row["data_limited"]) is True
        assert gk_row["status_label"] == "Insufficient data"

    def test_player_and_similarity_services(self):
        player_svc = PlayerService()
        cat = player_svc.get_scouting_catalog()
        assert not cat.empty
        saka_df = player_svc.filter_catalog(cat, search_text="Saka", min_minutes=450)
        assert not saka_df.empty
        saka_pid = int(saka_df.iloc[0]["player_id"])

        prof = player_svc.get_player_profile(saka_pid)
        assert prof["identity"]["full_name"] == "Bukayo Saka"
        assert prof["observed_totals"]["minutes_played"] > 0

        sim_svc = SimilarityService()
        stored_sim = sim_svc.get_stored_similar_players(saka_pid, limit=5)
        assert len(stored_sim) == 5

    def test_valuation_and_recruitment_services_and_edge_cases(self):
        val_svc = ValuationService()
        uv_df = val_svc.get_undervalued_players()
        assert not uv_df.empty
        rel_str = val_svc.get_value_bucket_reliability(15_000_000.0)
        assert "not statistical certainty" in rel_str

        rec_svc = RecruitmentService()
        pool = rec_svc.load_prepared_candidate_pool()
        assert len(pool) >= 1500

        pl_clubs = DataService().get_pl_clubs()
        cid = int(pl_clubs[0]["club_id"])
        shortlist = rec_svc.run_shortlist(
            prepared_pool=pool,
            target_club_id=cid,
            budget_eur=50_000_000.0,
            top_n=10,
        )
        assert len(shortlist) == 10
        assert shortlist["overall_score"].is_monotonic_decreasing
        assert (shortlist["acquisition_cost_eur"] <= 50_000_000.0).all()

        # Edge case: zero budget -> clean empty DataFrame (no crash)
        zero_budget = rec_svc.run_shortlist(
            prepared_pool=pool, target_club_id=cid, budget_eur=0.0, top_n=10
        )
        assert zero_budget.empty


class TestStreamlitPagesRenderHeadless:
    @pytest.mark.parametrize(
        "page_rel",
        [
            "app/Home.py",
            "app/pages/01_Squad_Analysis.py",
            "app/pages/02_Player_Scout.py",
            "app/pages/03_Similar_Players.py",
            "app/pages/04_Valuation.py",
            "app/pages/05_Recruitment.py",
            "app/pages/06_Role_Fit.py",
            "app/pages/07_Transfer_Simulator.py",
            "app/pages/08_League_Analytics.py",
            "app/pages/09_Model_Evaluation.py",
        ],
    )
    def test_page_renders_without_exception(self, page_rel: str):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / page_rel), default_timeout=45)
        at.run()
        assert not at.exception, f"{page_rel} raised exception: {at.exception}"
