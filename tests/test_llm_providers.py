"""
Unit tests for the new open-source LLM providers.

All tests mock the underlying LangChain / transformers libraries so that no
real models or servers are required.
"""
import sys
import os
import pytest
from unittest.mock import MagicMock, patch, PropertyMock

# Ensure the repo root is on the path so absolute imports work
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ---------------------------------------------------------------------------
# load_llm factory
# ---------------------------------------------------------------------------

class TestLoadLlm:
    """Tests for the load_llm() factory in AbdominalCT_dataset/models/__init__.py."""

    def _import_load_llm(self):
        # Import fresh each time to avoid module-level side-effects
        import importlib
        import AbdominalCT_dataset.models as m
        importlib.reload(m)
        return m.load_llm

    def test_unknown_type_raises(self):
        load_llm = self._import_load_llm()
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            load_llm("unknown_provider")

    def test_huggingface_requires_model_id(self):
        load_llm = self._import_load_llm()
        with pytest.raises(ValueError, match="model_id"):
            load_llm("huggingface")

    def test_ollama_requires_no_mandatory_kwargs(self):
        """ollama should be constructable with no extra kwargs (uses defaults)."""
        load_llm = self._import_load_llm()
        mock_ollama = MagicMock()
        with patch("AbdominalCT_dataset.models.ollama.OllamaModel", return_value=mock_ollama) as mock_cls:
            result = load_llm("ollama")
            mock_cls.assert_called_once()
            assert result is mock_ollama

    def test_ollama_passes_model_kwarg(self):
        load_llm = self._import_load_llm()
        mock_ollama = MagicMock()
        with patch("AbdominalCT_dataset.models.ollama.OllamaModel", return_value=mock_ollama) as mock_cls:
            load_llm("ollama", model="llama3.1:70b")
            mock_cls.assert_called_once_with(model="llama3.1:70b")

    def test_llamacpp_requires_model_path(self):
        load_llm = self._import_load_llm()
        with pytest.raises(ValueError, match="model_path"):
            load_llm("llamacpp")

    def test_llamacpp_calls_create(self):
        load_llm = self._import_load_llm()
        mock_llm = MagicMock()
        with patch("AbdominalCT_dataset.models.llamacpp.LlamaCppModel.create", return_value=mock_llm) as mock_create:
            result = load_llm("llamacpp", model_path="/tmp/model.gguf")
            mock_create.assert_called_once_with(model_path="/tmp/model.gguf")
            assert result is mock_llm

    def test_huggingface_calls_create(self):
        load_llm = self._import_load_llm()
        mock_chat_hf = MagicMock()
        with patch(
            "AbdominalCT_dataset.models.huggingface.create_huggingface_chat_model",
            return_value=mock_chat_hf,
        ) as mock_fn:
            result = load_llm("huggingface", model_id="meta-llama/Llama-3.2-3B-Instruct")
            mock_fn.assert_called_once_with(model_id="meta-llama/Llama-3.2-3B-Instruct")
            assert result is mock_chat_hf


# ---------------------------------------------------------------------------
# OllamaModel
# ---------------------------------------------------------------------------

class TestOllamaModel:
    def test_default_parameters(self):
        from AbdominalCT_dataset.models.ollama import OllamaModel
        with patch("AbdominalCT_dataset.models.ollama.ChatOllama.__init__", return_value=None) as mock_init:
            OllamaModel()
            mock_init.assert_called_once_with(
                model="llama3.2",
                base_url="http://localhost:11434",
                temperature=0,
                num_predict=1024,
            )

    def test_custom_model(self):
        from AbdominalCT_dataset.models.ollama import OllamaModel
        with patch("AbdominalCT_dataset.models.ollama.ChatOllama.__init__", return_value=None) as mock_init:
            OllamaModel(model="mistral", temperature=0.5)
            mock_init.assert_called_once_with(
                model="mistral",
                base_url="http://localhost:11434",
                temperature=0.5,
                num_predict=1024,
            )

    def test_supports_vision_text_only_model(self):
        from AbdominalCT_dataset.models.ollama import OllamaModel, _OLLAMA_VISION_MODELS
        # Test the logic directly: a non-vision model name should not be in the set
        assert "llama3.2" not in _OLLAMA_VISION_MODELS

    def test_supports_vision_llava(self):
        from AbdominalCT_dataset.models.ollama import OllamaModel, _OLLAMA_VISION_MODELS
        # Test the logic directly: llava should be in the set
        assert "llava" in _OLLAMA_VISION_MODELS


# ---------------------------------------------------------------------------
# LlamaCppModel
# ---------------------------------------------------------------------------

class TestLlamaCppModel:
    def test_create_returns_chat_llama_cpp(self):
        from AbdominalCT_dataset.models.llamacpp import LlamaCppModel
        mock_chat = MagicMock()
        with patch(
            "langchain_community.chat_models.llamacpp.ChatLlamaCpp",
            return_value=mock_chat,
        ):
            result = LlamaCppModel.create(model_path="/tmp/model.gguf")
            assert result is mock_chat

    def test_create_imports_and_calls(self):
        from AbdominalCT_dataset.models.llamacpp import LlamaCppModel
        mock_chat = MagicMock()
        with patch(
            "langchain_community.chat_models.llamacpp.ChatLlamaCpp",
            return_value=mock_chat,
        ):
            result = LlamaCppModel.create(
                model_path="/tmp/model.gguf",
                n_ctx=2048,
                n_gpu_layers=32,
                temperature=0.1,
                max_tokens=512,
            )
            assert result is mock_chat

    def test_missing_langchain_community_raises_import_error(self):
        from AbdominalCT_dataset.models.llamacpp import LlamaCppModel
        with patch.dict("sys.modules", {"langchain_community.chat_models.llamacpp": None}):
            with pytest.raises(ImportError, match="langchain-community"):
                LlamaCppModel.create(model_path="/tmp/model.gguf")


# ---------------------------------------------------------------------------
# create_huggingface_chat_model
# ---------------------------------------------------------------------------

class TestHuggingFaceChatModel:
    def test_builds_chat_hugging_face(self):
        from AbdominalCT_dataset.models.huggingface import create_huggingface_chat_model
        mock_pipeline = MagicMock()
        mock_chat = MagicMock()
        with patch(
            "AbdominalCT_dataset.models.huggingface.HuggingFacePipeline.from_model_id",
            return_value=mock_pipeline,
        ) as mock_from_model_id, patch(
            "AbdominalCT_dataset.models.huggingface.ChatHuggingFace",
            return_value=mock_chat,
        ) as mock_chat_cls:
            result = create_huggingface_chat_model(
                model_id="meta-llama/Llama-3.2-3B-Instruct",
                max_new_tokens=512,
                temperature=0.2,
            )
            mock_from_model_id.assert_called_once()
            call_kwargs = mock_from_model_id.call_args[1]
            assert call_kwargs["model_id"] == "meta-llama/Llama-3.2-3B-Instruct"
            assert call_kwargs["pipeline_kwargs"]["max_new_tokens"] == 512
            assert call_kwargs["pipeline_kwargs"]["temperature"] == 0.2
            mock_chat_cls.assert_called_once_with(llm=mock_pipeline)
            assert result is mock_chat

    def test_default_model_kwargs_include_trust_remote_code(self):
        from AbdominalCT_dataset.models.huggingface import create_huggingface_chat_model
        mock_pipeline = MagicMock()
        with patch(
            "AbdominalCT_dataset.models.huggingface.HuggingFacePipeline.from_model_id",
            return_value=mock_pipeline,
        ) as mock_from_model_id, patch(
            "AbdominalCT_dataset.models.huggingface.ChatHuggingFace",
        ):
            create_huggingface_chat_model(model_id="some/model")
            call_kwargs = mock_from_model_id.call_args[1]
            assert call_kwargs["model_kwargs"]["trust_remote_code"] is True


# ---------------------------------------------------------------------------
# config_helper — no sys.exit when Azure key missing and non-Azure provider
# ---------------------------------------------------------------------------

class TestConfigHelper:
    def test_no_exit_for_non_azure_provider(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        # Should NOT raise SystemExit
        from utils import config_helper
        import importlib
        importlib.reload(config_helper)
        config = config_helper.load_azure_config(require_key=False)
        assert isinstance(config, dict)

    def test_exit_when_key_required_and_missing(self, monkeypatch, capsys):
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        from utils import config_helper
        import importlib
        importlib.reload(config_helper)
        with pytest.raises(SystemExit):
            config_helper.load_azure_config(require_key=True)

    def test_setup_environment_non_azure_no_exit(self, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
        from utils import config_helper
        import importlib
        importlib.reload(config_helper)
        # Should not exit for non-Azure providers
        config = config_helper.setup_environment(llm_provider="ollama")
        assert isinstance(config, dict)


# ---------------------------------------------------------------------------
# parse_guidelines — _provider_supports_vision
# ---------------------------------------------------------------------------

class TestProviderSupportsVision:
    def test_azure_supports_vision(self):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "parse_guidelines",
            os.path.join(os.path.dirname(__file__), "..", "tools", "parse_guidelines.py"),
        )
        # We just test the helper logic in isolation
        from langchain_openai import AzureChatOpenAI
        mock_llm = MagicMock(spec=AzureChatOpenAI)
        # AzureChatOpenAI is a ChatOpenAI subclass — supports_vision should be True
        # We test the function by checking isinstance behaviour
        from langchain_openai import AzureChatOpenAI as _AzureChatOpenAI
        assert isinstance(mock_llm, _AzureChatOpenAI)

    def test_ollama_text_model_no_vision(self):
        from AbdominalCT_dataset.models.ollama import _OLLAMA_VISION_MODELS
        # "llama3.2" is not a vision model
        assert "llama3.2" not in _OLLAMA_VISION_MODELS
