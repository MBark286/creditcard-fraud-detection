import pytest

from src.core.config import Settings


def test_settings_ignores_unknown_env_file_keys(tmp_path):
    """
    Regression test: pydantic-settings defaults to extra="forbid" for
    values sourced from a .env file, so a stray/renamed key (a leftover
    from a prior refactor, a typo) used to crash the whole app at import
    time. It must be ignored instead.
    """
    env_file = tmp_path / ".env"
    env_file.write_text("SOME_STALE_KEY_FROM_A_PRIOR_REFACTOR=oops\n")

    Settings(_env_file=str(env_file))  # type: ignore[call-arg]  # must not raise


def test_cors_origins_accepts_plain_comma_separated_string():
    # The field is declared list[str]; the pre-validator below accepts a
    # plain str at runtime and coerces it, which mypy can't see statically.
    settings = Settings(CORS_ORIGINS="https://a.com,https://b.com")  # type: ignore[arg-type]
    assert settings.CORS_ORIGINS == ["https://a.com", "https://b.com"]


def test_cors_origins_still_accepts_a_real_list():
    settings = Settings(CORS_ORIGINS=["https://a.com"])
    assert settings.CORS_ORIGINS == ["https://a.com"]


@pytest.mark.parametrize(
    "raw,expected", [("debug", "DEBUG"), ("Warning", "WARNING"), ("INFO", "INFO")]
)
def test_log_level_is_case_normalized(raw, expected):
    settings = Settings(LOG_LEVEL=raw)
    assert expected == settings.LOG_LEVEL


def test_log_level_rejects_an_unknown_level():
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings(LOG_LEVEL="not_a_real_level")


def test_overriding_base_dir_cascades_to_derived_paths(tmp_path):
    """
    Regression test: ARTIFACTS_DIR/STATIC_DIR and the artifact sub-paths
    used to be computed from BASE_DIR's class-level default only, so
    overriding BASE_DIR alone silently left every derived path pointing
    at the original location.
    """
    settings = Settings(BASE_DIR=tmp_path)

    assert tmp_path / "artifacts" == settings.ARTIFACTS_DIR
    assert tmp_path / "static" == settings.STATIC_DIR
    assert tmp_path / "artifacts" / "model_data.pkl" == settings.MODEL_PATH
    assert tmp_path / "artifacts" / "scaler.pkl" == settings.SCALER_PATH


def test_explicitly_overriding_artifacts_dir_still_wins_over_base_dir(tmp_path):
    custom_artifacts = tmp_path / "custom_artifacts"
    settings = Settings(BASE_DIR=tmp_path, ARTIFACTS_DIR=custom_artifacts)

    assert custom_artifacts == settings.ARTIFACTS_DIR
    assert custom_artifacts / "model_data.pkl" == settings.MODEL_PATH
    # STATIC_DIR wasn't itself overridden, so it still cascades from BASE_DIR.
    assert tmp_path / "static" == settings.STATIC_DIR
