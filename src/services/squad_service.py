"""
src/services/squad_service.py
=============================
Service layer for PL Squad Analysis & Recruitment Needs (Section 10.1 & 11.1).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy.engine import Engine

from src.db.connection import get_engine
from src.db.repositories import ClubRepository, SquadRepository, ValuationRepository
from src.services.data_service import load_yaml_config


class SquadService:
    """Delivers PL club roster details, squad KPIs, position strength, and need priorities."""

    def __init__(self, engine: Engine | None = None) -> None:
        self.engine = engine or get_engine()
        self.squad_repo = SquadRepository(self.engine)
        self.club_repo = ClubRepository(self.engine)
        self.val_repo = ValuationRepository(self.engine)

        self.settings_cfg = load_yaml_config("settings.yaml")
        self.squad_cfg = load_yaml_config("squad.yaml")
        self.product_season: str = self.settings_cfg.get("settings", {}).get(
            "product_season", "2024-25"
        )
        self.config_version: str = "v1.0"

    def get_pl_clubs_list(self) -> list[dict[str, Any]]:
        return self.club_repo.get_pl_clubs()

    def get_league_highest_needs(self) -> pd.DataFrame:
        """Fetch #1 recruitment priority across all PL clubs for the Overview page."""
        df = self.squad_repo.get_squad_needs(
            season=self.product_season, config_version=self.config_version
        )
        if df.empty:
            return pd.DataFrame()
        valid = df[(~df["data_limited"]) & (df["priority"] == 1)].copy()
        valid = valid.sort_values("need_score", ascending=False).reset_index(drop=True)
        return valid

    def get_club_squad_overview(self, club_id: int) -> dict[str, Any]:
        """Fetch full roster, snapshot values, multi-club notes, and positional needs for a PL club."""
        all_pl_players = self.squad_repo.get_pl_squad_players_for_analysis(
            season=self.product_season, config_version=self.config_version
        )
        roster_df = all_pl_players[all_pl_players["club_id"] == club_id].copy()

        # Enrich with snapshot market value (2025-06-01) and 'also played for' notes
        snap_vals = self.val_repo.get_snapshot_market_values(season=self.product_season)
        if not snap_vals.empty:
            sv = snap_vals[["player_id", "market_value_eur"]].drop_duplicates("player_id")
            roster_df = roster_df.merge(sv, on="player_id", how="left")
        else:
            roster_df["market_value_eur"] = None

        multi_notes = self.club_repo.get_multi_club_notes(season=self.product_season)
        roster_df["also_played_for"] = roster_df["player_id"].map(multi_notes).fillna("")

        needs_df = self.squad_repo.get_squad_needs(
            club_id=club_id, season=self.product_season, config_version=self.config_version
        )

        # Unpack components_json into explicit readable columns
        need_rows = []
        for _, r in needs_df.iterrows():
            comp = r["components_json"] if isinstance(r["components_json"], dict) else {}
            is_dl = bool(r["data_limited"])
            need_rows.append(
                {
                    "position": r["specific_position"],
                    "position_group": r["position_group"],
                    "priority": int(r["priority"]) if pd.notna(r["priority"]) else None,
                    "need_score": float(r["need_score"]) if pd.notna(r["need_score"]) else None,
                    "data_limited": is_dl,
                    "position_strength": comp.get("position_strength"),
                    "target_strength": comp.get("target_strength"),
                    "depth_score": comp.get("depth_score"),
                    "weakness": comp.get("weakness"),
                    "depth_risk": comp.get("depth_risk"),
                    "age_risk": comp.get("age_risk"),
                    "performance_gap": comp.get("performance_gap"),
                    "n_players": comp.get("n_players", 0),
                    "n_scored": comp.get("n_scored", 0),
                    "ideal_depth": comp.get("ideal_depth", 2),
                    "status_label": "Insufficient data" if is_dl else "Scored",
                }
            )
        needs_table = pd.DataFrame(need_rows)

        # Club KPIs
        avg_age = (
            round(float(roster_df["age_at_snapshot"].dropna().mean()), 1)
            if not roster_df["age_at_snapshot"].dropna().empty
            else None
        )
        avg_val_m = (
            round(float(roster_df["market_value_eur"].dropna().mean()) / 1e6, 2)
            if not roster_df["market_value_eur"].dropna().empty
            else None
        )
        valid_needs = (
            needs_table[~needs_table["data_limited"]] if not needs_table.empty else pd.DataFrame()
        )
        strongest_str = "Insufficient data"
        weakest_str = "Insufficient data"
        top_priority_str = "Insufficient data"
        if not valid_needs.empty:
            by_str = valid_needs.sort_values("position_strength", ascending=False)
            strongest_str = (
                f"{by_str.iloc[0]['position']} ({by_str.iloc[0]['position_strength']:.1f})"
            )
            weakest_str = (
                f"{by_str.iloc[-1]['position']} ({by_str.iloc[-1]['position_strength']:.1f})"
            )
            by_pri = valid_needs.sort_values("priority")
            top_priority_str = (
                f"{by_pri.iloc[0]['position']} (Need {by_pri.iloc[0]['need_score']:.1f})"
            )

        return {
            "roster_df": roster_df,
            "needs_df": needs_table,
            "kpis": {
                "squad_size": len(roster_df),
                "avg_age": avg_age,
                "avg_market_value_m": avg_val_m,
                "strongest_position": strongest_str,
                "weakest_position": weakest_str,
                "top_priority": top_priority_str,
            },
        }
