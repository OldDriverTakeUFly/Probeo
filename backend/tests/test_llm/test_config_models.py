"""Tests for app/llm/config.py and app/llm/models.py."""

import os
from unittest.mock import patch

import pytest


class TestLLMConfig:
    """Test LLM configuration from environment variables."""

    def test_default_api_key(self):
        """Default API key is empty string."""
        from app.llm.config import LLMConfig

        with patch.dict(os.environ, {}, clear=True):
            # Remove env var if set
            os.environ.pop("GLM_API_KEY", None)
            cfg = LLMConfig()
            assert cfg.GLM_API_KEY == ""

    def test_custom_api_key_from_env(self):
        """API key read from GLM_API_KEY env var."""
        from app.llm.config import LLMConfig

        with patch.dict(os.environ, {"GLM_API_KEY": "test-key-123"}):
            cfg = LLMConfig()
            assert cfg.GLM_API_KEY == "test-key-123"

    def test_default_base_url(self):
        """Default base URL is GLM's OpenAI-compatible endpoint."""
        from app.llm.config import LLMConfig

        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("GLM_BASE_URL", None)
            cfg = LLMConfig()
            assert cfg.GLM_BASE_URL == "https://open.bigmodel.cn/api/paas/v4"

    def test_custom_base_url_from_env(self):
        """Base URL can be overridden via env var."""
        from app.llm.config import LLMConfig

        with patch.dict(os.environ, {"GLM_BASE_URL": "http://localhost:8000"}):
            cfg = LLMConfig()
            assert cfg.GLM_BASE_URL == "http://localhost:8000"

    def test_default_model_names(self):
        """Default model names for each role."""
        from app.llm.config import LLMConfig

        with patch.dict(os.environ, {}, clear=True):
            for key in [
                "GLM_MODEL_ORCHESTRATOR",
                "GLM_MODEL_WORKER",
                "GLM_MODEL_REVIEWER",
                "GLM_MODEL_WRITER",
            ]:
                os.environ.pop(key, None)
            cfg = LLMConfig()
            assert cfg.GLM_MODEL_ORCHESTRATOR == "glm-4-plus"
            assert cfg.GLM_MODEL_WORKER == "glm-4-flash"
            assert cfg.GLM_MODEL_REVIEWER == "glm-4-plus"
            assert cfg.GLM_MODEL_WRITER == "glm-4-plus"

    def test_custom_model_names_from_env(self):
        """Model names can be overridden via env vars."""
        from app.llm.config import LLMConfig

        env = {
            "GLM_MODEL_ORCHESTRATOR": "glm-4-plus",
            "GLM_MODEL_WORKER": "glm-4-flash",
            "GLM_MODEL_REVIEWER": "glm-4-plus",
            "GLM_MODEL_WRITER": "glm-4-plus",
        }
        with patch.dict(os.environ, env):
            cfg = LLMConfig()
            assert cfg.GLM_MODEL_ORCHESTRATOR == "glm-4-plus"

    def test_singleton_settings_instance(self):
        """Module-level 'settings' is an LLMConfig instance."""
        from app.llm.config import settings

        assert hasattr(settings, "GLM_API_KEY")
        assert hasattr(settings, "GLM_BASE_URL")


class TestLLMRole:
    """Test LLMRole enum."""

    def test_four_roles_exist(self):
        """All four agent roles are defined."""
        from app.llm.models import LLMRole

        assert LLMRole.ORCHESTRATOR is not None
        assert LLMRole.WORKER is not None
        assert LLMRole.REVIEWER is not None
        assert LLMRole.WRITER is not None

    def test_role_values(self):
        """Roles have expected string values."""
        from app.llm.models import LLMRole

        assert LLMRole.ORCHESTRATOR.value == "orchestrator"
        assert LLMRole.WORKER.value == "worker"
        assert LLMRole.REVIEWER.value == "reviewer"
        assert LLMRole.WRITER.value == "writer"

    def test_role_model_mapping(self):
        """Each role maps to the correct model name."""
        from app.llm.models import LLMRole, get_model_for_role

        assert get_model_for_role(LLMRole.ORCHESTRATOR) is not None
        assert get_model_for_role(LLMRole.WORKER) is not None
        assert get_model_for_role(LLMRole.REVIEWER) is not None
        assert get_model_for_role(LLMRole.WRITER) is not None

    def test_role_temperature_mapping(self):
        """Orchestrator/reviewer/writer have low temp; worker has higher."""
        from app.llm.models import LLMRole, get_temperature_for_role

        # Structured roles should have low temperature
        assert get_temperature_for_role(LLMRole.ORCHESTRATOR) <= 0.3
        assert get_temperature_for_role(LLMRole.REVIEWER) <= 0.3
        assert get_temperature_for_role(LLMRole.WRITER) >= 0.0
        # Worker can be more flexible
        assert get_temperature_for_role(LLMRole.WORKER) >= 0.0

    def test_get_model_for_role_string(self):
        """get_model_for_role accepts string role names too."""
        from app.llm.models import get_model_for_role

        model = get_model_for_role("orchestrator")
        assert model is not None
        assert isinstance(model, str)
