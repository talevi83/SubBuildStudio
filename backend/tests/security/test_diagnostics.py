"""Problem reports: the technical details never carry API keys, tokens, e-mail addresses or the user's name."""
from __future__ import annotations

from pathlib import Path

import pytest

from app.core import diagnostics as dx

pytestmark = pytest.mark.security

# Key-shaped test values are put together at run time, so the repository's secret scan (pre-commit)
# never sees a full key in the source
FAKE_GOOGLE_KEY = "AIza" + "SyA1b2C3d4E5f6G7h8I9j0KlMnOpQrStUvW"
FAKE_LEAK_KEY = "AIza" + "SyLeakLeakLeakLeakLeakLeak1"


@pytest.mark.parametrize("secret", [
    FAKE_GOOGLE_KEY,
    "sk-proj-AbCdEfGhIjKlMnOpQrStUvWx",
    "sk-ant-api03-AbCdEfGhIjKlMnOpQrSt",
    "hf_AbCdEfGhIjKlMnOpQrStUvWxYz",
    "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz1234",
])
def test_known_key_shapes_are_removed(secret):
    text = dx.redact(f"Translation failed with key {secret} (400)")
    assert secret not in text and "<redacted>" in text


def test_key_value_pairs_urls_bearer_and_emails():
    raw = ("GEMINI_API_KEY=abcdef123456 token: 'xyz98765432' Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload "
           "GET https://api.example.com/v1/models?key=SECRETVALUE123&alt=json from tal@example.com")
    text = dx.redact(raw)
    for leaked in ("abcdef123456", "xyz98765432", "eyJhbGciOiJIUzI1NiJ9", "SECRETVALUE123", "tal@example.com"):
        assert leaked not in text
    assert "alt=json" in text  # the rest of the line stays readable


def test_user_names_in_paths_and_exact_known_secrets():
    raw = r"Opened C:\Users\Alice\Videos\clip.mp4 and /home/alice/x.mkv; session abcd1234efgh5678"
    text = dx.redact(raw, extra_secrets=["abcd1234efgh5678"])
    assert "Alice" not in text and "/home/alice" not in text
    assert r"C:\Users\<user>\Videos\clip.mp4" in text and "abcd1234efgh5678" not in text
    assert str(Path.home()) not in dx.redact(f"cache at {Path.home()}/x")


def test_report_has_the_facts_and_a_scrubbed_log(client, monkeypatch):
    from app.core.auth import SESSION_TOKEN

    monkeypatch.setattr(dx, "log_tail", lambda *a, **k: f"ERROR boom key={FAKE_LEAK_KEY} token {SESSION_TOKEN}")
    monkeypatch.setattr("app.core.hardware.get_hardware_info",
                        lambda: {"gpu_name": "RTX 4070", "vram_total_mb": 12282, "cuda_available": True, "cpu_count": 16})
    res = client.get("/api/system/diagnostics")
    assert res.status_code == 200
    text = res.json()["text"]
    assert "- Version:" in text and "RTX 4070, 12282 MB (CUDA)" in text and "Recent server log" in text
    assert FAKE_LEAK_KEY not in text and SESSION_TOKEN not in text
    assert client.get("/api/system/diagnostics", headers={"X-SubBuild-Token": ""}).status_code == 401
