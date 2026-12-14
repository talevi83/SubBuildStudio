"""Unit tests for Ollama Cloud discovery, pricing/cost estimation, routing, thinking controls, and OpenRouter."""
from unittest.mock import patch

import httpx
import pytest

from app.core import model_discovery
from app.core.model_catalog import UsageTracker, estimate_job_cost, request_cost
from app.core.provider_catalog import _ollama_param_billions, build_model_entry, infer_provider_from_model
from app.core.provider_keys import ResolvedProviderKey
from app.core.user_settings import AppSettings, GeminiCallSettings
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


def test_ollama_cloud_per_token_pricing_and_estimate_job_cost():
    local_entry = build_model_entry(
        "ollama",
        "qwen2.5:7b",
        available=True,
        key_ids=["key_local"],
        base_url="http://localhost:11434",
    )
    assert local_entry["is_local"] is True
    assert local_entry["input_per_m"] == 0.0
    assert local_entry["episode_cost_usd"] == 0.0

    for mid, exp_in, exp_out in (
        ("gemma4:31b", 0.14, 0.40),
        ("glm-5.3-flash", 0.15, 0.50),
        ("gpt-oss:120b", 0.15, 0.60),
    ):
        ent = build_model_entry(
            "ollama",
            mid,
            available=True,
            key_ids=["key_cloud"],
            base_url="https://ollama.com",
        )
        assert ent["is_local"] is False
        assert ent["input_per_m"] == exp_in
        assert ent["output_per_m"] == exp_out
        assert ent["episode_cost_usd"] is not None and ent["episode_cost_usd"] > 0
        assert ent["movie_cost_usd"] is not None and ent["movie_cost_usd"] > ent["episode_cost_usd"]

    model_discovery._cache[("ollama", "key_cloud")] = {
        "fetched_at": 9999999999.0,
        "models": [("gemma4:31b", {"base_url": "https://ollama.com"})],
        "error": None,
    }
    model_discovery._cache[("ollama", "key_local")] = {
        "fetched_at": 9999999999.0,
        "models": [("qwen2.5:7b", {"base_url": "http://localhost:11434"})],
        "error": None,
    }
    cloud_key = ResolvedProviderKey(
        id="key_cloud",
        provider="ollama",
        label="Cloud",
        api_key="ol-key",
        base_url="https://ollama.com",
        source="vault",
    )
    local_key = ResolvedProviderKey(
        id="key_local",
        provider="ollama",
        label="Local",
        api_key="",
        base_url="http://localhost:11434",
        source="vault",
    )

    def _fake_resolve(prov, *, key_id=None, allow_local_ollama_fallback=True):
        return cloud_key if key_id == "key_cloud" else local_key

    with patch("app.core.provider_keys.resolve_secret_key", side_effect=_fake_resolve):
        cloud_settings = AppSettings(
            translation=GeminiCallSettings(provider="ollama", model="gemma4:31b", key_id="key_cloud"),
            glossary=GeminiCallSettings(provider="ollama", model="gemma4:31b", key_id="key_cloud"),
            vision=GeminiCallSettings(provider="ollama", model="gemma4:31b", key_id="key_cloud"),
        )
        est = estimate_job_cost(2700.0, True, False, cloud_settings)
        assert est["stages"]["translation"]["cost_usd"] > 0
        assert est["stages"]["glossary"]["cost_usd"] > 0

        local_settings = AppSettings(
            translation=GeminiCallSettings(provider="ollama", model="qwen2.5:7b", key_id="key_local"),
            glossary=GeminiCallSettings(provider="ollama", model="qwen2.5:7b", key_id="key_local"),
            vision=GeminiCallSettings(provider="ollama", model="gemma4:31b", key_id="key_cloud"),
        )
        est_local = estimate_job_cost(2700.0, True, False, local_settings)
        assert est_local["stages"]["translation"]["cost_usd"] == 0.0
        assert est_local["stages"]["glossary"]["cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_openrouter_discovery_pricing_and_execution(monkeypatch):
    class _FakeResponse:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeClient:
        def __init__(self, auth_status=200):
            self.auth_status = auth_status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, headers=None):
            if url.endswith("/auth/key"):
                return _FakeResponse(self.auth_status, {"data": {"label": "ok"}})
            return _FakeResponse(
                200,
                {
                    "data": [
                        {
                            "id": "qwen/qwen4-35b-a3b",
                            "name": "Qwen: Qwen4 35B A3B",
                            "context_length": 131072,
                            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
                            "pricing": {"prompt": "0.00000025", "completion": "0.0000010"},
                        },
                        {
                            "id": "openai/dall-e-3",
                            "name": "DALL-E 3",
                            "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]},
                            "pricing": {"prompt": "0", "completion": "0"},
                        },
                    ]
                },
            )

    with patch.object(httpx, "AsyncClient", lambda **kw: _FakeClient(auth_status=401)):
        with pytest.raises(RuntimeError, match="OpenRouter HTTP 401"):
            await model_discovery._fetch_openrouter_models("bad-key", None)

    with patch.object(httpx, "AsyncClient", lambda **kw: _FakeClient(auth_status=200)):
        discovered = await model_discovery._fetch_openrouter_models("sk-or-v1-good", None)

    assert len(discovered) == 1
    mid, meta = discovered[0]
    assert mid == "qwen/qwen4-35b-a3b"
    assert meta["input_per_m"] == 0.25
    assert meta["output_per_m"] == 1.0
    assert "vision" in meta["capabilities"]

    model_discovery._cache[("openrouter", "key_or")] = {
        "fetched_at": 9999999999.0,
        "models": discovered,
        "error": None,
    }
    assert infer_provider_from_model("qwen/qwen4-35b-a3b") == "openrouter"
    entry = build_model_entry(
        "openrouter",
        "qwen/qwen4-35b-a3b",
        available=True,
        key_ids=["key_or"],
        capabilities=meta["capabilities"],
        display_label=meta["label"],
        input_per_m=meta["input_per_m"],
        output_per_m=meta["output_per_m"],
    )
    assert entry["label"] == "Qwen: Qwen4 35B A3B"
    assert entry["input_per_m"] == 0.25
    assert entry["output_per_m"] == 1.0
    assert entry["episode_cost_usd"] > 0
    assert request_cost("qwen/qwen4-35b-a3b", 1_000_000, 1_000_000, provider="openrouter") == pytest.approx(1.25)

    seen = []

    async def _fake_post(url, headers, payload, *, timeout, provider_label):
        seen.append((url, headers, payload, provider_label))
        return {
            "choices": [{"message": {"content": '{"status":"ok"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.00042},
        }

    usage = UsageTracker()
    with patch.object(llm_client, "_post_json_with_retry", side_effect=_fake_post):
        res = await llm_client.call_text_json(
            ProviderSpec(provider="openrouter", model="qwen/qwen4-35b-a3b", api_key="sk-or-v1-good"),
            system_instruction='Return JSON {"status":"ok"}.',
            prompt="Ping",
            usage=usage,
            stage="translation",
        )
    assert res.provider == "openrouter"
    assert seen[0][0] == "https://openrouter.ai/api/v1/chat/completions"
    assert "HTTP-Referer" in seen[0][1]
    assert seen[0][1]["X-Title"] == "SubBuild Studio"
    assert seen[0][3] == "OpenRouter"
    assert usage.stages["translation"].cost_usd == pytest.approx(0.00042)


def test_translation_batch_size_setting_and_ollama_cloud_defaults(monkeypatch):
    from pydantic import ValidationError
    from app.core.model_catalog import estimate_job_cost
    from app.core.user_settings import AppSettings, load_settings
    from app.providers.translation.gemini_provider import default_batch_size_for_model

    # Ollama Cloud models default to 35-line batches; local Ollama stays at 18
    assert default_batch_size_for_model("ollama", "gemma4:31b", 35, base_url="https://ollama.com") == 35
    assert default_batch_size_for_model("ollama", "gemma4:31b:cloud", 35) == 35
    assert default_batch_size_for_model("ollama", "qwen2.5:14b", 35) == 18
    assert default_batch_size_for_model("ollama", "gemma4:12b", 35, base_url="http://127.0.0.1:11434") == 18

    # AppSettings normalization and bounds for translation_batch_size
    base = load_settings().model_dump()
    assert AppSettings.model_validate({**base, "translation_batch_size": ""}).translation_batch_size is None
    assert AppSettings.model_validate({**base, "translation_batch_size": 0}).translation_batch_size is None
    assert AppSettings.model_validate({**base, "translation_batch_size": "45"}).translation_batch_size == 45
    with pytest.raises(ValidationError):
        AppSettings.model_validate({**base, "translation_batch_size": 2})
    with pytest.raises(ValidationError):
        AppSettings.model_validate({**base, "translation_batch_size": 200})

    # estimate_job_cost honors explicit translation_batch_size and Ollama Cloud 35 default
    monkeypatch.setattr(
        "app.core.model_discovery.lookup_ollama_base_url_for_model",
        lambda m: "https://ollama.com" if m == "gemma4:31b" else None,
    )
    cloud_auto = AppSettings.model_validate({
        **base,
        "translation": {"provider": "ollama", "model": "gemma4:31b", "key_id": None, "thinking": "default", "flex": False},
        "translation_batch_size": None,
    })
    cloud_60 = AppSettings.model_validate({
        **base,
        "translation": {"provider": "ollama", "model": "gemma4:31b", "key_id": None, "thinking": "default", "flex": False},
        "translation_batch_size": 60,
    })
    est_auto = estimate_job_cost(2700, True, False, cloud_auto)
    est_60 = estimate_job_cost(2700, True, False, cloud_60)
    assert est_auto["stages"]["translation"]["requests"] == 18  # ceil(630 / 35)
    assert est_60["stages"]["translation"]["requests"] == 11    # ceil(630 / 60)
    assert est_60["stages"]["translation"]["input_tokens"] < est_auto["stages"]["translation"]["input_tokens"]


@pytest.mark.asyncio
async def test_openrouter_reasoning_off_by_default_and_fallbacks():
    from app.core.provider_catalog import build_model_entry
    from app.providers.llm import ProviderSpec
    import app.providers.llm.client as llm_client

    entry = build_model_entry("openrouter", "qwen/qwen4-35b-a3b", available=True, key_ids=["key_or"])
    assert entry["thinking"] == ["default", "off", "low", "medium", "high"]
    assert entry["default_level"] == "off"

    seen_payloads = []

    async def _post_ok(url, headers, payload, *, timeout, provider_label):
        seen_payloads.append(payload)
        return {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    # Default / off disables hidden reasoning on OpenRouter hybrid models
    with patch.object(llm_client, "_post_json_with_retry", side_effect=_post_ok):
        await llm_client.call_text_json(
            ProviderSpec(provider="openrouter", model="qwen/qwen4-35b-a3b", api_key="sk-or-v1-test", thinking="default"),
            system_instruction="Return JSON.",
            prompt="Hi",
        )
        await llm_client.call_text_json(
            ProviderSpec(provider="openrouter", model="qwen/qwen4-35b-a3b", api_key="sk-or-v1-test", thinking="low"),
            system_instruction="Return JSON.",
            prompt="Hi",
        )

    assert seen_payloads[0]["reasoning"] == {"effort": "none"}
    assert seen_payloads[0]["max_completion_tokens"] == 8192
    assert seen_payloads[1]["reasoning"] == {"effort": "low"}
    assert seen_payloads[1]["max_completion_tokens"] >= 24576

    # Mandatory-reasoning model returns HTTP 400 on effort=none -> falls back to effort=low (24576), then strips reasoning if still 400
    fallback_payloads = []

    async def _post_with_400_fallbacks(url, headers, payload, *, timeout, provider_label):
        fallback_payloads.append(dict(payload))
        if len(fallback_payloads) < 3:
            raise RuntimeError("OpenRouter HTTP 400: reasoning effort none not supported")
        return {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }

    with patch.object(llm_client, "_post_json_with_retry", side_effect=_post_with_400_fallbacks):
        await llm_client.call_text_json(
            ProviderSpec(provider="openrouter", model="qwen/qwen4-35b-a3b", api_key="sk-or-v1-test", thinking="default"),
            system_instruction="Return JSON.",
            prompt="Hi",
        )

    assert fallback_payloads[0]["reasoning"] == {"effort": "none"}
    assert fallback_payloads[1]["reasoning"] == {"effort": "low"}
    assert fallback_payloads[1]["max_completion_tokens"] >= 24576
    assert "reasoning" not in fallback_payloads[2]

