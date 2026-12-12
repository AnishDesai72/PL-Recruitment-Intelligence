"""
src/analytics/simulator.py
==========================
Transfer Package Simulator & Projected Squad Improvement Engine (Prompt 16a / P10).

Conforms to PROJECT_CONTEXT.md Section 10.10:
- Computes before/after positional strengths and slot-weighted squad average
  when adding a selected transfer package of incoming candidates to a PL club's
  2024-25 product-season roster.
- Outputs are explicitly framed as "Projected squad metric improvement"
  (scenario analysis only, never a claim about real-world league finish).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analytics.squad import CANONICAL_POSITIONS, compute_position_strength

OUTFIELD_SIM_POSITIONS = [p for p in CANONICAL_POSITIONS if p != "GK"]


def simulate_transfer_package(
    current_roster_df: pd.DataFrame,
    incoming_candidates: pd.DataFrame,
    squad_config: dict[str, Any],
    budget_eur: float | None = None,
) -> dict[str, Any]:
    """Simulate adding incoming_candidates onto current_roster_df and recompute metrics."""
    cfg = squad_config.get("squad", squad_config)
    starter_slots: dict[str, int] = cfg.get("starter_slots", {})

    # Normalize incoming candidates to roster schema
    in_df = incoming_candidates.copy()
    if "candidate_player_id" in in_df.columns and "player_id" not in in_df.columns:
        in_df["player_id"] = in_df["candidate_player_id"]
    if "minutes_total" in in_df.columns:
        if "club_minutes" not in in_df.columns:
            in_df["club_minutes"] = in_df["minutes_total"]
        if "season_minutes" not in in_df.columns:
            in_df["season_minutes"] = in_df["minutes_total"]
    if "is_low_sample" not in in_df.columns:
        in_df["is_low_sample"] = False

    # Build combined post-transfer roster (avoid duplicating existing roster player_id)
    existing_pids = (
        set(current_roster_df["player_id"].astype(int)) if not current_roster_df.empty else set()
    )
    new_only = in_df[~in_df["player_id"].astype(int).isin(existing_pids)].copy()
    after_roster = pd.concat([current_roster_df, new_only], ignore_index=True)

    # Compare position-by-position strengths (before vs after)
    position_deltas: list[dict[str, Any]] = []
    before_weighted_num = 0.0
    before_weighted_den = 0.0
    after_weighted_num = 0.0
    after_weighted_den = 0.0

    for pos in OUTFIELD_SIM_POSITIONS:
        slots = int(starter_slots.get(pos, 1))
        b_df = current_roster_df[current_roster_df["primary_position"] == pos]
        a_df = after_roster[after_roster["primary_position"] == pos]

        b_str = compute_position_strength(b_df, starter_slots=slots)
        a_str = compute_position_strength(a_df, starter_slots=slots)

        delta: float | None = None
        if b_str is not None and a_str is not None:
            delta = round(a_str - b_str, 2)
            before_weighted_num += slots * b_str
            before_weighted_den += slots
            after_weighted_num += slots * a_str
            after_weighted_den += slots
        elif b_str is None and a_str is not None:
            # Data-limited position newly populated by incoming signing(s)
            delta = None
            after_weighted_num += slots * a_str
            after_weighted_den += slots

        n_added = int((new_only["primary_position"] == pos).sum()) if not new_only.empty else 0
        position_deltas.append(
            {
                "position": pos,
                "starter_slots": slots,
                "signings_added": n_added,
                "strength_before": b_str,
                "strength_after": a_str,
                "projected_delta": delta,
            }
        )

    squad_avg_before = (
        round(before_weighted_num / before_weighted_den, 2) if before_weighted_den > 0 else None
    )
    squad_avg_after = (
        round(after_weighted_num / after_weighted_den, 2) if after_weighted_den > 0 else None
    )
    total_delta = (
        round(squad_avg_after - squad_avg_before, 2)
        if (squad_avg_before is not None and squad_avg_after is not None)
        else None
    )

    total_cost = (
        round(float(new_only["acquisition_cost_eur"].sum()), 2)
        if not new_only.empty and "acquisition_cost_eur" in new_only.columns
        else 0.0
    )
    remaining_budget = round(float(budget_eur) - total_cost, 2) if budget_eur is not None else None
    avg_age = (
        round(float(new_only["age_at_snapshot"].dropna().mean()), 1)
        if not new_only.empty
        and "age_at_snapshot" in new_only.columns
        and not new_only["age_at_snapshot"].dropna().empty
        else None
    )
    avg_perf = (
        round(float(new_only["performance_score"].dropna().mean()), 1)
        if not new_only.empty
        and "performance_score" in new_only.columns
        and not new_only["performance_score"].dropna().empty
        else None
    )
    avg_rec = (
        round(float(new_only["overall_score"].dropna().mean()), 1)
        if not new_only.empty
        and "overall_score" in new_only.columns
        and not new_only["overall_score"].dropna().empty
        else None
    )

    return {
        "n_signings": len(new_only),
        "total_cost_eur": total_cost,
        "remaining_budget_eur": remaining_budget,
        "positions_filled": (
            new_only["primary_position"].value_counts().to_dict() if not new_only.empty else {}
        ),
        "avg_incoming_age": avg_age,
        "avg_incoming_performance": avg_perf,
        "avg_recruitment_score": avg_rec,
        "squad_strength_before": squad_avg_before,
        "squad_strength_after": squad_avg_after,
        "projected_squad_metric_improvement": total_delta,
        "position_deltas_df": pd.DataFrame(position_deltas),
    }
