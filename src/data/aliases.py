"""Club alias resolver for mapping external club names to canonical Transfermarkt clubs."""

import csv
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClubAlias:
    source_system: str
    raw_club_name: str
    canonical_club_name: str
    source_club_id_tm: str


def normalize_club_name(name: str) -> str:
    """Normalize club name for resilient dictionary lookup."""
    if not isinstance(name, str):
        return ""
    # Strip accents / diacritics
    n = unicodedata.normalize("NFKD", name)
    n = "".join(c for c in n if not unicodedata.combining(c))
    # Lowercase and standardize spacing/punctuation
    n = n.lower().replace("-", " ").replace(".", "").replace("'", "")
    return " ".join(n.split())


class ClubAliasResolver:
    """Loads and resolves club names from data/reference/club_aliases.csv."""

    def __init__(self, alias_file_path: Path | None = None):
        if alias_file_path is None:
            alias_file_path = (
                Path(__file__).resolve().parent.parent.parent
                / "data"
                / "reference"
                / "club_aliases.csv"
            )
        self.alias_file_path = Path(alias_file_path)
        self._aliases_by_exact: dict[tuple[str, str], ClubAlias] = {}
        self._aliases_by_norm: dict[tuple[str, str], ClubAlias] = {}
        self._all_aliases: list[ClubAlias] = []
        self._load()

    def _load(self) -> None:
        if not self.alias_file_path.exists():
            return

        with open(self.alias_file_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                alias = ClubAlias(
                    source_system=row["source_system"].strip(),
                    raw_club_name=row["raw_club_name"].strip(),
                    canonical_club_name=row["canonical_club_name"].strip(),
                    source_club_id_tm=str(row["source_club_id_tm"]).strip(),
                )
                self._all_aliases.append(alias)

                key_exact = (alias.source_system.lower(), alias.raw_club_name.lower())
                self._aliases_by_exact[key_exact] = alias

                key_norm = (
                    alias.source_system.lower(),
                    normalize_club_name(alias.raw_club_name),
                )
                self._aliases_by_norm[key_norm] = alias

    def resolve(self, raw_name: str, source_system: str = "top5_merged") -> ClubAlias | None:
        """Resolve a raw club name to its canonical ClubAlias."""
        if not raw_name:
            return None

        sys_lower = source_system.lower()
        exact_key = (sys_lower, raw_name.strip().lower())
        if exact_key in self._aliases_by_exact:
            return self._aliases_by_exact[exact_key]

        norm_key = (sys_lower, normalize_club_name(raw_name))
        if norm_key in self._aliases_by_norm:
            return self._aliases_by_norm[norm_key]

        # Fallback across any source_system
        for (s, n), alias in self._aliases_by_norm.items():
            if n == norm_key[1]:
                return alias

        return None

    def get_all(self) -> list[ClubAlias]:
        return list(self._all_aliases)

    def audit_coverage(self, raw_names: Iterable[str], source_system: str = "top5_merged") -> dict:
        """Audit coverage for a list of raw club names."""
        resolved = []
        unresolved = []
        for name in raw_names:
            alias = self.resolve(name, source_system)
            if alias is not None:
                resolved.append((name, alias))
            else:
                unresolved.append(name)
        return {"resolved": resolved, "unresolved": unresolved}
