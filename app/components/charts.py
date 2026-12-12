"""
app/components/charts.py
========================
Reusable Plotly visualisations for the Streamlit dashboard.
Zero decorative charts — every chart conveys structured analytical data cleanly.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def chart_position_strength_vs_target(needs_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of Club Position Strength vs PL 75th-Percentile Target Strength."""
    df = needs_df[~needs_df["data_limited"]].copy()
    fig = go.Figure()
    if df.empty:
        return fig

    fig.add_trace(
        go.Bar(
            name="Club Position Strength",
            x=df["position"],
            y=df["position_strength"],
            marker_color="#1d4ed8",
            text=df["position_strength"].round(1),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="PL Target (75th Pct)",
            x=df["position"],
            y=df["target_strength"],
            marker_color="#94a3b8",
            text=df["target_strength"].round(1),
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 105], title="Score (0–100)"),
        xaxis=dict(title="Position"),
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def chart_need_components(needs_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of Overall Need Score ordered by priority."""
    df = needs_df[~needs_df["data_limited"]].sort_values("need_score", ascending=True)
    if df.empty:
        return go.Figure()
    fig = px.bar(
        df,
        x="need_score",
        y="position",
        orientation="h",
        color="need_score",
        color_continuous_scale="RdYlGn_r",
        range_x=[0, 100],
        text="need_score",
        labels={"need_score": "Need Score (0–100)", "position": "Position"},
    )
    fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
    fig.update_layout(
        height=340,
        margin=dict(l=20, r=30, t=20, b=20),
        coloraxis_showscale=False,
    )
    return fig


def chart_player_percentiles(percentiles_json: dict[str, dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart comparing Pooled (Big-5) vs League-Relative percentiles."""
    rows = []
    for feat, vals in percentiles_json.items():
        if isinstance(vals, dict) and vals.get("pooled") is not None:
            rows.append(
                {
                    "Feature": feat.replace("_", " ").title(),
                    "Pooled Big-5 Pct": vals["pooled"],
                    "League-Relative Pct": vals.get("league"),
                }
            )
    if not rows:
        return go.Figure()
    df = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Big-5 Pooled Percentile",
            y=df["Feature"],
            x=df["Pooled Big-5 Pct"],
            orientation="h",
            marker_color="#2563eb",
        )
    )
    fig.add_trace(
        go.Bar(
            name="League-Relative Percentile",
            y=df["Feature"],
            x=df["League-Relative Pct"],
            orientation="h",
            marker_color="#10b981",
        )
    )
    fig.update_layout(
        barmode="group",
        xaxis=dict(range=[0, 105], title="Percentile (0–100)"),
        height=max(320, 42 * len(df)),
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def chart_radar_comparison(
    anchor_name: str,
    anchor_pcts: dict[str, float],
    comp_name: str,
    comp_pcts: dict[str, float],
) -> go.Figure:
    """Radar overlay comparing pooled percentiles between anchor and similar player."""
    common_feats = [
        f
        for f in anchor_pcts
        if f in comp_pcts and anchor_pcts[f] is not None and comp_pcts[f] is not None
    ]
    if len(common_feats) < 3:
        return go.Figure()

    labels = [f.replace("_", " ").title() for f in common_feats]
    a_vals = [float(anchor_pcts[f]) for f in common_feats] + [float(anchor_pcts[common_feats[0]])]
    c_vals = [float(comp_pcts[f]) for f in common_feats] + [float(comp_pcts[common_feats[0]])]
    labels_closed = labels + [labels[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=a_vals, theta=labels_closed, fill="toself", name=anchor_name, line_color="#2563eb"
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=c_vals, theta=labels_closed, fill="toself", name=comp_name, line_color="#f59e0b"
        )
    )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        height=400,
        margin=dict(l=40, r=40, t=30, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    )
    return fig


def chart_valuation_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of Model Estimated Value (€M) vs Transfermarkt Reference Value (€M)."""
    sub = df[df["reference_value_eur"].notna() & (df["reference_value_eur"] > 0)].copy()
    if sub.empty:
        return go.Figure()
    sub["Model €M"] = sub["model_value_eur"] / 1e6
    sub["TM Ref €M"] = sub["reference_value_eur"] / 1e6
    fig = px.scatter(
        sub,
        x="TM Ref €M",
        y="Model €M",
        color="confidence_level",
        hover_data=["full_name", "primary_position", "club_name", "performance_score"],
        color_discrete_map={"high": "#16a34a", "medium": "#eab308", "low": "#dc2626"},
        labels={
            "TM Ref €M": "Transfermarkt Snapshot Value (€M)",
            "Model €M": "Model Estimated Value (€M)",
        },
    )
    max_v = max(sub["TM Ref €M"].max(), sub["Model €M"].max())
    fig.add_shape(type="line", x0=0, y0=0, x1=max_v, y1=max_v, line=dict(color="gray", dash="dash"))
    fig.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
    return fig
