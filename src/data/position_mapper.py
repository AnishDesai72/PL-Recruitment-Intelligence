"""
src/data/position_mapper.py
============================
Maps raw Transfermarkt sub_position strings to canonical positions.

The mapping table is loaded from config/positions.yaml
(key: transfermarkt_sub_positions).  The mapper is a lightweight stateless
wrapper; call it at module level to avoid re-reading yaml on every player row.

Usage
-----
    from src.data.position_mapper import PositionMapper
    mapper = PositionMapper()
    pos = mapper.map("Centre-Back")          # → 'CB'
    pos = mapper.map("Unknown Position")     # → None
    pos = mapper.map_or_default("GK stuff")  # → 'ST' (fallback)
"""

from __future__ import annotations

from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Default config path — resolved relative to the project root
# ---------------------------------------------------------------------------
_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent.parent / "config" / "positions.yaml"


class PositionMapper:
    """Maps raw Transfermarkt sub_position strings to canonical positions.

    Parameters
    ----------
    config_path:
        Path to ``positions.yaml``.  Defaults to the project-level
        ``config/positions.yaml``.
    """

    #: Canonical positions recognised by the schema CHECK constraint.
    CANONICAL: frozenset[str] = frozenset({"GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"})

    def __init__(self, config_path: Path | str | None = None) -> None:
        path = Path(config_path) if config_path else _DEFAULT_CONFIG
        with path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        raw_map: dict[str, str] = cfg.get("transfermarkt_sub_positions", {})
        # Validate that every target value is a known canonical position
        for sub, canon in raw_map.items():
            if canon not in self.CANONICAL:
                raise ValueError(
                    f"positions.yaml: '{sub}' maps to '{canon}' which is not "
                    f"a canonical position ({self.CANONICAL})"
                )
        self._map: dict[str, str] = raw_map

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def map(self, sub_position: str | None) -> str | None:
        """Return the canonical position for *sub_position*, or ``None``.

        The lookup is case-sensitive (Transfermarkt uses title-case strings
        like ``'Centre-Back'``).  Returns ``None`` when *sub_position* is
        ``None`` or not found in the config map.

        Parameters
        ----------
        sub_position:
            Raw Transfermarkt sub-position label.

        Returns
        -------
        str or None
            Canonical position code, or ``None`` when unmapped.
        """
        if sub_position is None:
            return None
        return self._map.get(sub_position)

    def map_strict(self, sub_position: str | None) -> str:
        """Like :meth:`map` but raises ``KeyError`` on unknown input.

        Parameters
        ----------
        sub_position:
            Raw Transfermarkt sub-position label.

        Returns
        -------
        str
            Canonical position code.

        Raises
        ------
        KeyError
            When *sub_position* is not found in the config map.
        """
        result = self.map(sub_position)
        if result is None:
            raise KeyError(f"No canonical mapping for sub_position={sub_position!r}")
        return result

    def known_sub_positions(self) -> list[str]:
        """Return all raw TM sub-positions recognised by this mapper."""
        return list(self._map.keys())

    def __repr__(self) -> str:  # pragma: no cover
        return f"PositionMapper(entries={len(self._map)})"
