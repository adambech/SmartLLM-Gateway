
from pydantic import SecretStr

from smartllm_gateway.core.config import Settings


def test_default_settings():
    settings = Settings()

    assert settings.app_name == "SmartLLM Gateway"
    assert settings.app_version == "0.1.0"
    assert settings.debug is False
    assert settings.api_prefix == "/api/v1"
    assert settings.log_level == "INFO"


def test_environment_variable_override(monkeypatch):
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings()

    assert settings.debug is True
    assert settings.log_level == "DEBUG"

def test_api_key_is_secret(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-123")

    settings = Settings()

    assert isinstance(settings.openai_api_key, SecretStr)
    assert settings.openai_api_key.get_secret_value() == "test-secret-123"
    assert "test-secret-123" not in str(settings.openai_api_key)
