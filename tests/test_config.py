import pytest

from app.core.config import load_runtime_settings, require_azure_config
from app.core.schemas import RuntimeSettings


def test_settings_load_without_any_credentials(tmp_path, monkeypatch):
    for name in ("LLM_PROVIDER", "EMBEDDING_PROVIDER", "AZURE_OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    settings = load_runtime_settings(
        settings_path=str(tmp_path / "missing.yaml"),
        env_path=str(tmp_path / "missing.env"),
    )
    assert settings.azure_openai_api_key == ""
    assert settings.groundedness_threshold == 4


def test_blank_env_value_does_not_override_yaml(tmp_path, monkeypatch):
    yaml_file = tmp_path / "settings.yaml"
    yaml_file.write_text('app:\n  llm_provider: "ollama"\n', encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", "   ")
    settings = load_runtime_settings(
        settings_path=str(yaml_file), env_path=str(tmp_path / "missing.env")
    )
    assert settings.llm_provider == "ollama"


def test_env_overrides_yaml_and_provider_is_normalised(tmp_path, monkeypatch):
    yaml_file = tmp_path / "settings.yaml"
    yaml_file.write_text('app:\n  llm_provider: "azure"\n', encoding="utf-8")
    monkeypatch.setenv("LLM_PROVIDER", " Mock ")
    settings = load_runtime_settings(
        settings_path=str(yaml_file), env_path=str(tmp_path / "missing.env")
    )
    assert settings.llm_provider == "mock"


def test_invalid_max_parallel_models_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MAX_PARALLEL_MODELS", "many")
    with pytest.raises(ValueError, match="MAX_PARALLEL_MODELS"):
        load_runtime_settings(
            settings_path=str(tmp_path / "missing.yaml"),
            env_path=str(tmp_path / "missing.env"),
        )


def test_api_key_is_hidden_from_repr():
    settings = RuntimeSettings(azure_openai_api_key="not-a-real-key")
    assert "not-a-real-key" not in repr(settings)


def test_require_azure_config_rejects_missing_and_placeholder_values():
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_ENDPOINT"):
        require_azure_config("", "", "", purpose="testing")
    with pytest.raises(RuntimeError, match="AZURE_OPENAI_API_KEY"):
        require_azure_config(
            "https://example.invalid/", "<your-key>", "deployment", purpose="testing"
        )
    # Fully configured (dummy) values pass without echoing them anywhere.
    require_azure_config(
        "https://example.invalid/", "dummy", "deployment", purpose="testing"
    )
