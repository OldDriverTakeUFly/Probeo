"""Tests for app/llm/provider.py."""

from unittest.mock import MagicMock, patch

import pytest


class TestGetLLM:
    """Test get_llm factory function."""

    @patch("app.llm.provider.ChatOpenAI")
    def test_returns_chat_openai_instance(self, mock_chat):
        """get_llm returns a ChatOpenAI instance."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        llm = get_llm("orchestrator")
        assert llm is not None
        mock_chat.assert_called_once()

    @patch("app.llm.provider.ChatOpenAI")
    def test_uses_config_base_url(self, mock_chat):
        """get_llm passes the configured base_url."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        get_llm("orchestrator")
        call_kwargs = mock_chat.call_args[1]
        assert "base_url" in call_kwargs
        assert call_kwargs["base_url"] == "https://open.bigmodel.cn/api/paas/v4"

    @patch("app.llm.provider.ChatOpenAI")
    def test_uses_config_api_key(self, mock_chat):
        """get_llm passes the configured api_key."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        get_llm("orchestrator")
        call_kwargs = mock_chat.call_args[1]
        assert "api_key" in call_kwargs

    @patch("app.llm.provider.ChatOpenAI")
    def test_sets_model_for_role(self, mock_chat):
        """get_llm sets the model appropriate for the role."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        get_llm("orchestrator")
        call_kwargs = mock_chat.call_args[1]
        assert "model" in call_kwargs
        assert call_kwargs["model"] is not None

    @patch("app.llm.provider.ChatOpenAI")
    def test_sets_temperature(self, mock_chat):
        """get_llm sets temperature for the role."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        get_llm("orchestrator")
        call_kwargs = mock_chat.call_args[1]
        assert "temperature" in call_kwargs

    @patch("app.llm.provider.ChatOpenAI")
    def test_invalid_role_raises(self, mock_chat):
        """get_llm raises ValueError for unknown role."""
        from app.llm.provider import get_llm

        with pytest.raises(ValueError, match="Unknown role"):
            get_llm("nonexistent_role")

    @patch("app.llm.provider.ChatOpenAI")
    def test_accepts_enum_role(self, mock_chat):
        """get_llm accepts LLMRole enum members."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm
        from app.llm.models import LLMRole

        llm = get_llm(LLMRole.WORKER)
        assert llm is not None

    @patch("app.llm.provider.ChatOpenAI")
    def test_all_four_roles_work(self, mock_chat):
        """All four roles produce valid ChatOpenAI instances."""
        mock_chat.return_value = MagicMock()
        from app.llm.provider import get_llm

        for role in ["orchestrator", "worker", "reviewer", "writer"]:
            llm = get_llm(role)
            assert llm is not None
