"""ProviderSpec.is_local: a key-less local Ollama is usable (speaker_match relied on this attribute)."""
import pytest

from app.providers.llm import ProviderSpec

pytestmark = pytest.mark.unit


def test_local_ollama_needs_no_key():
    assert ProviderSpec("ollama", "qwen2.5", "", base_url="http://localhost:11434").is_local
    assert ProviderSpec("ollama", "qwen2.5", "", base_url=None).is_local  # the default local URL
    assert not ProviderSpec("ollama", "qwen2.5", "k", base_url="https://ollama.com").is_local
    assert not ProviderSpec("google", "gemini", "k").is_local
