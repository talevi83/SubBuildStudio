"""GEMINI_API_KEY moves out of the plain-text backend/.env into the key vault (DPAPI-encrypted on
Windows) - once, safely, and without breaking stages that had picked the ".env" key."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.core import config as cfg
from app.core import provider_keys as pk
from app.core.config import settings

pytestmark = pytest.mark.unit

KEY = "AIzaSyMigrateMe1234567890"


@pytest.fixture
def env_and_vault(tmp_path: Path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(f"GEMINI_BATCH_SIZE=35\r\nGEMINI_API_KEY={KEY}\r\nPORT=8000\r\n", encoding="utf-8")
    storage = tmp_path / "storage"
    storage.mkdir()
    monkeypatch.setattr(cfg, "env_file_path", lambda: env)
    monkeypatch.setattr(settings, "storage_dir", storage)
    monkeypatch.setattr(settings, "gemini_api_key", KEY)
    saved = {}
    monkeypatch.setattr("app.core.provider_keys._drop_env_key_from_settings", lambda key_id: saved.setdefault("id", key_id))
    return env, storage, saved


def test_env_key_moves_into_the_vault(env_and_vault):
    env, _storage, saved = env_and_vault
    key_id = pk.migrate_env_google_key()

    assert key_id == pk.LEGACY_GOOGLE_KEY_ID
    text = env.read_bytes().decode("utf-8")
    assert KEY not in text
    assert "GEMINI_BATCH_SIZE=35\r\n" in text and "PORT=8000\r\n" in text  # rest of the file untouched
    assert settings.gemini_api_key is None
    resolved = pk.resolve_secret_key("google", allow_local_ollama_fallback=False)
    assert resolved is not None and resolved.api_key == KEY and resolved.source == "vault"
    # A stage that had chosen the ".env" key keeps working
    assert pk.resolve_secret_key("google", key_id="env_google").api_key == KEY
    assert saved["id"] == pk.LEGACY_GOOGLE_KEY_ID
    # Nothing left to do on the next start
    assert pk.migrate_env_google_key() is None


def test_a_key_already_in_the_vault_is_not_duplicated(env_and_vault):
    env, _storage, saved = env_and_vault
    existing = pk.add_key("google", KEY, label="My key")
    assert pk.migrate_env_google_key() == existing["id"]
    assert [k["id"] for k in pk.list_keys("google")] == [existing["id"]]
    assert KEY not in env.read_text(encoding="utf-8")
    assert saved["id"] == existing["id"]


def test_moved_key_does_not_take_over_an_existing_default(env_and_vault):
    _env, _storage, _saved = env_and_vault
    other = pk.add_key("google", "AIzaOtherDefault000000", label="Work")
    pk.migrate_env_google_key()
    defaults = [k["id"] for k in pk.list_keys("google") if k["is_default"]]
    assert defaults == [other["id"]]


def test_key_from_the_process_environment_is_left_alone(env_and_vault, monkeypatch):
    env, storage, _saved = env_and_vault
    monkeypatch.setattr(settings, "gemini_api_key", "AIzaFromTheEnvironment00")
    assert pk.migrate_env_google_key() is None
    assert KEY in env.read_text(encoding="utf-8")
    assert not (storage / "provider_keys.json").exists()


def test_unreadable_vault_keeps_the_key_in_env(env_and_vault):
    env, storage, _saved = env_and_vault
    (storage / "provider_keys.json").write_text("{ not json", encoding="utf-8")
    assert pk.migrate_env_google_key() is None
    assert KEY in env.read_text(encoding="utf-8")
    assert (storage / "provider_keys.json").read_text(encoding="utf-8") == "{ not json"


def test_failed_vault_write_keeps_the_key_in_env(env_and_vault, monkeypatch):
    env, _storage, _saved = env_and_vault

    def broken(_rows):
        raise OSError("disk full")

    monkeypatch.setattr(pk, "_write_raw", broken)
    with pytest.raises(OSError):
        pk.migrate_env_google_key()
    assert KEY in env.read_text(encoding="utf-8")


def test_placeholder_key_is_not_migrated(env_and_vault, monkeypatch):
    env, storage, _saved = env_and_vault
    env.write_text("GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8")
    monkeypatch.setattr(settings, "gemini_api_key", "your_gemini_api_key_here")
    assert pk.migrate_env_google_key() is None
    assert not (storage / "provider_keys.json").exists()


def test_legacy_put_and_clear_only_touch_their_own_row(env_and_vault):
    env, _storage, _saved = env_and_vault
    work = pk.add_key("google", "AIzaWorkKey0000000000", label="Work")
    pk.set_legacy_google_key("AIzaLegacyKey000000000")
    assert KEY not in env.read_text(encoding="utf-8")  # the old .env copy is gone too
    ids = {k["id"] for k in pk.list_keys("google")}
    assert ids == {work["id"], pk.LEGACY_GOOGLE_KEY_ID}
    pk.set_legacy_google_key("")
    keys = pk.list_keys("google")
    assert [k["id"] for k in keys] == [work["id"]] and keys[0]["is_default"] is True


def test_saved_stage_choices_of_env_google_are_repointed(tmp_path: Path, monkeypatch):
    from app.core import user_settings

    monkeypatch.setattr(settings, "storage_dir", tmp_path)
    current = user_settings.load_settings()
    current.translation.key_id = "env_google"
    user_settings.save_settings(current)

    pk._drop_env_key_from_settings(pk.LEGACY_GOOGLE_KEY_ID)

    reloaded = user_settings.load_settings()
    assert reloaded.translation.key_id == pk.LEGACY_GOOGLE_KEY_ID
    assert reloaded.glossary.key_id != "env_google"
