"""Unit tests for Ollama Cloud discovery, metadata parsing, key routing, and thinking controls."""
import types
from unittest.mock import patch

import pytest

from app.core import model_discovery
from app.core.provider_catalog import _ollama_param_billions, build_model_entry, infer_provider_from_model
from app.core.provider_keys import ResolvedProviderKey
from app.providers.llm import ProviderSpec, client as llm_client, resolve_ollama_secret_key


@pytest.fixture(autouse=True)
def _clean_discovery_cache():
    snapshot = dict(model_discovery._cache)
    model_discovery._cache.clear()
    yield
    model_discovery._cache.clear()
    model_discovery._cache.update(snapshot)


def test_infer_provider_and_param_billions_for_ollama_cloud_models():
    model_discovery._cache[("ollama", "key_cloud")] = {
        "fetched_at": 9999999999.0,
        "models": [
            ("glm-5.3-flash", {"capabilities": ["completion", "thinking", "vision"], "details": {"parameter_size": 321323031390}, "base_url": "https://ollama.com"}),
            ("kimi-k3", {"capabilities": ["completion", "vision"], "details": {}, "base_url": "https://ollama.com"}),
            ("minimax-m3", {"capabilities": ["completion", "thinking", "vision"], "details": {"parameter_size": 0}, "base_url": "https://ollama.com"}),
        ],
        "error": None,
    }

    assert infer_provider_from_model("glm-5.3-flash") == "ollama"
    assert infer_provider_from_model("kimi-k3") == "ollama"
    assert infer_provider_from_model("unknown-custom-model") is None

    assert _ollama_param_billions("mimo-v2.6-pro", {"parameter_size": 1020000000000}) == 1020.0
    assert _ollama_param_billions("minimax-m3", {"parameter_size": 0}) is None

    entry = build_model_entry(
        "ollama",
        "minimax-m3",
        available=True,
        key_ids=["key_cloud"],
        base_url="https://ollama.com",
        capabilities=["completion", "thinking", "vision"],
        details={"parameter_size": 0},
    )
    assert entry["is_local"] is False
    assert "(Cloud)" in entry["label"]
    assert entry["tasks"] == ["translation", "glossary", "vision"]
    assert "translation" in entry["recommended_for"]

    qwen4_entry = build_model_entry(
        "ollama",
        "qwen4:35b",
        available=True,
        key_ids=["key_cloud"],
        base_url="https://ollama.com",
        capabilities=["completion", "thinking", "vision"],
        details={"parameter_size": "35B"},
    )
    assert "translation" in qwen4_entry["recommended_for"]


def test_resolve_ollama_secret_key_routes_cloud_model_when_local_is_default():
    local_key = ResolvedProviderKey(
        id="key_local",
        provider="ollama",
        label="Local Ollama",
        api_key="",
        base_url="http://localhost:11434",
        source="vault",
    )
    cloud_key = ResolvedProviderKey(
        id="key_cloud",
        provider="ollama",
        label="private",
        api_key="ol-secret-cloud-key",
        base_url="https://ollama.com",
        source="vault",
    )

    model_discovery._cache[("ollama", "key_local")] = {
        "fetched_at": 9999999999.0,
        "models": [("qwen2.5:7b", {"base_url": "http://localhost:11434"})],
        "error": None,
    }
    model_discovery._cache[("ollama", "key_cloud")] = {
        "fetched_at": 9999999999.0,
        "models": [("gemma4:31b", {"base_url": "https://ollama.com"})],
        "error": None,
    }

    def _fake_resolve(provider, *, key_id=None, allow_local_ollama_fallback=True):
        assert provider == "ollama"
        if key_id == "key_cloud":
            return cloud_key
        return local_key

    with patch("app.providers.llm.client.resolve_secret_key", side_effect=_fake_resolve):
        routed_cloud = resolve_ollama_secret_key("gemma4:31b", key_id=None)
        routed_local = resolve_ollama_secret_key("qwen2.5:7b", key_id=None)

    assert routed_cloud is not None and routed_cloud.id == "key_cloud"
    assert routed_cloud.base_url == "https://ollama.com"
    assert routed_local is not None and routed_local.id == "key_local"


@pytest.mark.asyncio
async def test_call_ollama_disables_thinking_on_check_and_retries_400():
    seen_payloads = []

    async def _fake_post(url, headers, payload, *, timeout, provider_label):
        seen_payloads.append(dict(payload))
        # First call returns HTTP 400 on the first model to test fallback retry
        if len(seen_payloads) == 1 and payload["model"] == "glm-5.3-flash":
            raise RuntimeError("Ollama HTTP 400: unsupported option")
        return {"message": {"content": '{"status":"ok"}'}, "prompt_eval_count": 12, "eval_count": 4}

    with patch.object(llm_client, "_post_json_with_retry", side_effect=_fake_post):
        spec_glm = ProviderSpec(
            provider="ollama",
            model="glm-5.3-flash",
            api_key="ol-key",
            base_url="https://ollama.com",
        )
        res = await llm_client.call_text_json(
            spec_glm,
            system_instruction='Reply JSON {"status":"ok"}.',
            prompt="Ping",
            stage="check",
        )
        assert '"ok"' in res.text
        assert seen_payloads[0]["think"] is False
        assert "think" not in seen_payloads[1]

        spec_oss = ProviderSpec(
            provider="ollama",
            model="gpt-oss:120b",
            api_key="ol-key",
            base_url="https://ollama.com",
        )
        await llm_client.call_text_json(
            spec_oss,
            system_instruction='Reply JSON {"status":"ok"}.',
            prompt="Ping",
            stage="check",
        )
        assert seen_payloads[2]["think"] == "low"
