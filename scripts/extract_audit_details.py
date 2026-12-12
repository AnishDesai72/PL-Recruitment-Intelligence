"""Extract all details from deep_audit.json for data_audit.md generation."""

import json
from pathlib import Path

project_root = Path(__file__).parent.parent
audit_path = project_root / "data" / "raw" / "deep_audit.json"

raw = audit_path.read_text(encoding="utf-8").replace("NaN", "null")
d = json.loads(raw)

print("=== PL Squad Sizes ===")
for club, sz in sorted(d.get("pl_squad_sizes_from_appearances", {}).items()):
    print(f"  {club}: {sz}")

print()
print("=== Sample by Season (450min outfield) ===")
print(json.dumps(d.get("sample_by_season", {}), indent=2))

print()
print("=== Valuation snapshot ===")
print(f"  Players with val in 2025 snapshot: {d.get('players_with_val_2025')}")
print(f"  Players with val in 2026 snapshot: {d.get('players_with_val_2026')}")

print()
print("=== Top5 position vocab (raw) ===")
for pos, cnt in sorted(d.get("top5_positions_raw", {}).items(), key=lambda x: -x[1]):
    print(f"  {pos}: {cnt}")

print()
print("=== TM sub-positions (top 20) ===")
items = sorted(d.get("tm_sub_positions_raw", {}).items(), key=lambda x: -x[1])[:20]
for sp, cnt in items:
    print(f"  {sp}: {cnt}")

print()
print("=== Name matching sample (all 30) ===")
nm = d.get("name_matching_sample", [])
for x in nm:
    print(f"  {x}")

print()
print("=== At-risk summary ===")
for col, stats in d.get("at_risk_summary", {}).items():
    nr = stats.get("null_rate_pct", {})
    print(f"  {col}:")
    for season, rate in nr.items():
        rate_str = f"{rate:.1f}%" if rate is not None else "NULL"
        print(f"    {season}: {rate_str} null")

print()
print("=== Competitions (5 leagues) ===")
top5_ids = {"GB1", "ES1", "L1", "IT1", "FR1"}
for comp in d.get("competitions", []):
    if comp.get("competition_id") in top5_ids:
        print(f"  {comp}")

print()
print("=== Full at_risk_summary keys ===")
print(list(d.get("at_risk_summary", {}).keys()))
