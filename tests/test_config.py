import pytest

from src.config.settings import CONFIG_DIR, AppConfig, load_config


def test_valid_config_loads():
    config = load_config()
    assert isinstance(config, AppConfig)
    assert config.settings.settings.product_season == "2024-25"
    assert config.settings.settings.currency == "EUR"
    assert "Premier League" in config.settings.tracked_leagues
    assert config.valuation.valuation.max_valuation_staleness_days == 270


def test_breaking_recruitment_weights_fails(tmp_path):
    # Copy all yaml configs to tmp_path and break recruitment weights
    for yaml_file in CONFIG_DIR.glob("*.yaml"):
        (tmp_path / yaml_file.name).write_text(
            yaml_file.read_text(encoding="utf-8"), encoding="utf-8"
        )

    bad_recruitment = (
        (tmp_path / "recruitment.yaml")
        .read_text(encoding="utf-8")
        .replace("performance: 0.25", "performance: 0.80")
    )
    (tmp_path / "recruitment.yaml").write_text(bad_recruitment, encoding="utf-8")

    with pytest.raises(Exception) as exc_info:
        load_config(config_dir=tmp_path)
    assert "weights must sum to 1.0" in str(exc_info.value).lower()


def test_breaking_need_weights_fails(tmp_path):
    for yaml_file in CONFIG_DIR.glob("*.yaml"):
        (tmp_path / yaml_file.name).write_text(
            yaml_file.read_text(encoding="utf-8"), encoding="utf-8"
        )

    bad_squad = (
        (tmp_path / "squad.yaml")
        .read_text(encoding="utf-8")
        .replace("weakness: 0.35", "weakness: 0.90")
    )
    (tmp_path / "squad.yaml").write_text(bad_squad, encoding="utf-8")

    with pytest.raises(Exception) as exc_info:
        load_config(config_dir=tmp_path)
    assert "need weights must sum to 1.0" in str(exc_info.value).lower()
