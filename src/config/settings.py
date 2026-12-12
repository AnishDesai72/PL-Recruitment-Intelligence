"""
Configuration loaders and Pydantic validation models.
Loads YAML configurations from the config/ directory and validates constraints:
- Weights sum to 1.0
- Canonical positions match domain definitions
- Required random seeds and snapshot dates are present
- as_of_date matches product season snapshot date
"""

import math
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"

CANONICAL_POSITIONS = {"GK", "CB", "FB", "DM", "CM", "AM", "W", "ST"}


def _float_equal(a: float, b: float, tol: float = 1e-4) -> bool:
    return math.isclose(a, b, abs_tol=tol)


class GeneralSettings(BaseModel):
    as_of_date: str
    product_season: str
    validation_only_seasons: list[str]
    currency: str = "EUR"
    random_seed: int = 42


class ScoutingConfig(BaseModel):
    min_minutes: int = 450
    default_top_n: int = 10
    min_feature_coverage: float = 0.90
    min_weight_coverage: float = 0.85
    percentile_position_source: str = "primary_position"


class SettingsConfig(BaseModel):
    settings: GeneralSettings
    tracked_leagues: list[str]
    client_league: str
    scouting: ScoutingConfig


class MatchingRuleScores(BaseModel):
    A: float
    B: float
    C: float
    D: float
    E: float


class AppearancesCheckConfig(BaseModel):
    minutes_rel_tol: float = 0.10
    minutes_abs_tol: int = 90
    goals_abs_tol: int = 1


class MatchingConfig(BaseModel):
    auto_accept_threshold: float = 0.85
    scores: MatchingRuleScores
    fuzzy_name_min_similarity: float = 0.90
    age_tolerance_years: int = 1
    appearances_check: AppearancesCheckConfig
    zero_fill_allowlist: list[str] = Field(default_factory=list)


class ConfidenceHigh(BaseModel):
    min_minutes: int = 1350
    min_completeness: float = 0.85
    min_mapping_confidence: float = 0.95
    alt_mapping_confidence_with_appearances_check: float = 0.90


class ConfidenceMedium(BaseModel):
    min_minutes: int = 450
    min_completeness: float = 0.60


class ConfidenceConfig(BaseModel):
    high: ConfidenceHigh
    medium: ConfidenceMedium


class MatchingRootConfig(BaseModel):
    matching: MatchingConfig
    confidence: ConfidenceConfig


class NeedWeights(BaseModel):
    weakness: float = 0.35
    depth_risk: float = 0.25
    age_risk: float = 0.15
    performance_gap: float = 0.25

    @model_validator(mode="after")
    def validate_sum(self):
        total = self.weakness + self.depth_risk + self.age_risk + self.performance_gap
        if not _float_equal(total, 1.0):
            raise ValueError(f"Need weights must sum to 1.0, got {total}")
        return self


class DepthBlend(BaseModel):
    quantity: float = 0.40
    quality: float = 0.60

    @model_validator(mode="after")
    def validate_sum(self):
        total = self.quantity + self.quality
        if not _float_equal(total, 1.0):
            raise ValueError(f"Depth blend weights must sum to 1.0, got {total}")
        return self


class SquadConfig(BaseModel):
    ideal_depth: dict[str, int]
    starter_slots: dict[str, int]
    age_risk_threshold: dict[str, int]
    depth_weights: list[float]
    depth_blend: DepthBlend
    need_weights: NeedWeights
    target_percentile: int = 75
    membership_min_minutes: int = 0

    @model_validator(mode="after")
    def validate_positions(self):
        for k in self.ideal_depth:
            if k not in CANONICAL_POSITIONS:
                raise ValueError(f"Non-canonical position {k} in ideal_depth")
        for k in self.starter_slots:
            if k not in CANONICAL_POSITIONS:
                raise ValueError(f"Non-canonical position {k} in starter_slots")
        for k in self.age_risk_threshold:
            if k not in CANONICAL_POSITIONS:
                raise ValueError(f"Non-canonical position {k} in age_risk_threshold")
        return self


class SquadRootConfig(BaseModel):
    squad: SquadConfig


class OofConfig(BaseModel):
    n_splits: int = 5
    group_by: str = "player_id"
    train_seasons: list[str]


class UndervaluedConfig(BaseModel):
    min_pct: float = 25.0
    min_eur: float = 2000000.0


class ValuationConfig(BaseModel):
    target_transform: str = "log1p"
    snapshot_dates: dict[str, str]
    max_valuation_staleness_days: int = 270
    max_cost_value_staleness_days: int = 365
    candidate_models: list[str]
    context_only_baseline: bool = True
    oof: OofConfig
    undervalued: UndervaluedConfig
    forbidden_features: list[str]


class SimilarityConfig(BaseModel):
    top_n_stored: int = 25
    default_scope: str = "same_primary_position"


class ClusteringConfig(BaseModel):
    candidate_k: list[int]
    n_init: int = 20


class ValuationRootConfig(BaseModel):
    valuation: ValuationConfig
    similarity: SimilarityConfig
    clustering: ClusteringConfig


class RecruitmentWeights(BaseModel):
    performance: float = 0.25
    role_fit: float = 0.20
    value: float = 0.20
    need: float = 0.15
    age: float = 0.10
    similarity: float = 0.10

    @model_validator(mode="after")
    def validate_sum(self):
        total = (
            self.performance + self.role_fit + self.value + self.need + self.age + self.similarity
        )
        if not _float_equal(total, 1.0):
            raise ValueError(f"Recruitment weights must sum to 1.0, got {total}")
        return self


class ValueSplit(BaseModel):
    undervaluation: float = 0.50
    efficiency: float = 0.50

    @model_validator(mode="after")
    def validate_sum(self):
        total = self.undervaluation + self.efficiency
        if not _float_equal(total, 1.0):
            raise ValueError(f"Value split weights must sum to 1.0, got {total}")
        return self


class AgeFitConfig(BaseModel):
    min: int = 18
    max: int = 32
    decay_years: int = 4


class PositionMatchFactor(BaseModel):
    same_primary: float = 1.0
    same_group: float = 0.5


class RecruitmentConfig(BaseModel):
    weights: RecruitmentWeights
    renormalize_missing_components: bool = True
    value_split: ValueSplit
    cost_floor_eur: float = 2000000.0
    fee_premium: float = 1.0
    age: AgeFitConfig
    position_match_factor: PositionMatchFactor
    exclude_low_confidence: bool = True


class OptimizationConfig(BaseModel):
    solver: str = "cp_sat"
    num_workers: int = 1
    random_seed: int = 42
    time_limit_seconds: int = 30
    cost_unit_eur: int = 100000
    alternative_plans: int = 3


class RecruitmentRootConfig(BaseModel):
    recruitment: RecruitmentConfig
    optimization: OptimizationConfig | None = None


class FeatureWeight(BaseModel):
    weight: float
    higher_is_better: bool = True
    at_risk: bool = False


class FeaturesConfig(BaseModel):
    features: dict[str, dict[str, FeatureWeight]]

    @model_validator(mode="after")
    def validate_feature_weights(self):
        for pos, feat_dict in self.features.items():
            if pos not in CANONICAL_POSITIONS:
                raise ValueError(f"Position {pos} in features is not canonical")
            total = sum(f.weight for f in feat_dict.values())
            if not _float_equal(total, 1.0, tol=1e-3):
                raise ValueError(f"Feature weights for position {pos} must sum to 1.0, got {total}")
        return self


class RoleFeatureWeight(BaseModel):
    weight: float
    higher_is_better: bool = True


class RoleDefinition(BaseModel):
    label: str
    positions: list[str]
    description: str = ""
    weights: dict[str, RoleFeatureWeight]

    @model_validator(mode="after")
    def validate_role(self):
        for pos in self.positions:
            if pos not in CANONICAL_POSITIONS or pos == "GK":
                raise ValueError(f"Role {self.label} contains invalid outfield position: {pos}")
        total = sum(fw.weight for fw in self.weights.values())
        if not _float_equal(total, 1.0, tol=1e-3):
            raise ValueError(f"Role '{self.label}' weights must sum to 1.0, got {total}")
        return self


class RolesRootConfig(BaseModel):
    roles: dict[str, RoleDefinition]


class AppConfig(BaseModel):
    settings: SettingsConfig
    matching: MatchingRootConfig
    squad: SquadRootConfig
    valuation: ValuationRootConfig
    recruitment: RecruitmentRootConfig
    features: FeaturesConfig
    roles: RolesRootConfig | None = None

    @model_validator(mode="after")
    def validate_cross_config(self):
        prod_season = self.settings.settings.product_season
        snapshot_dates = self.valuation.valuation.snapshot_dates
        if prod_season not in snapshot_dates:
            raise ValueError(f"Product season {prod_season} missing from valuation.snapshot_dates")
        prod_snapshot = snapshot_dates[prod_season]
        if self.settings.settings.as_of_date != prod_snapshot:
            raise ValueError(
                f"as_of_date ({self.settings.settings.as_of_date}) must equal product season snapshot date ({prod_snapshot})"
            )
        return self


def load_yaml(file_path: Path) -> dict:
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with open(file_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_dir: Path | None = None) -> AppConfig:
    cd = config_dir or CONFIG_DIR
    settings_data = load_yaml(cd / "settings.yaml")
    matching_data = load_yaml(cd / "matching.yaml")
    squad_data = load_yaml(cd / "squad.yaml")
    valuation_data = load_yaml(cd / "valuation.yaml")
    recruitment_data = load_yaml(cd / "recruitment.yaml")
    features_data = load_yaml(cd / "features.yaml")
    roles_path = cd / "roles.yaml"
    roles_cfg = RolesRootConfig(**load_yaml(roles_path)) if roles_path.exists() else None

    return AppConfig(
        settings=SettingsConfig(**settings_data),
        matching=MatchingRootConfig(**matching_data),
        squad=SquadRootConfig(**squad_data),
        valuation=ValuationRootConfig(**valuation_data),
        recruitment=RecruitmentRootConfig(**recruitment_data),
        features=FeaturesConfig(**features_data),
        roles=roles_cfg,
    )
