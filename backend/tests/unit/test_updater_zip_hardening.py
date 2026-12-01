"""ZIP updates (installs without .git): a signed release is installed from exactly the commit its
signature covers, and files a release dropped are removed (and restored by a rollback)."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from app.core import updater

pytestmark = pytest.mark.unit

SIGNED_SHA = "abcdef1234567890abcdef1234567890abcdef12"
OTHER_SHA = "0123456789012345678901234567890123456789"


def _install(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    root = tmp_path / "app"
    (root / "backend").mkdir(parents=True)
    (root / "frontend" / "dist").mkdir(parents=True)
    (root / "VERSION").write_text("1.5.0\n", encoding="utf-8")
    (root / "backend" / "requirements.txt").write_text("fastapi==0.100\n", encoding="utf-8")
    (root / "backend" / ".env").write_text("SECRET=keep\n", encoding="utf-8")
    (root / "frontend" / "package.json").write_text('{"name":"frontend"}\n', encoding="utf-8")
    (root / "frontend" / "dist" / "index.html").write_text("<html/>", encoding="utf-8")
    for rel, content in (files or {}).items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(content, encoding="utf-8")
    return root


def _zip_bytes(top_dir: str, files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel, content in files.items():
            zf.writestr(f"{top_dir}/{rel}", content)
    return buf.getvalue()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _status() -> dict:
    return {
        "current_version": "1.5.0", "current_commit": "", "branch": "", "update_available": True,
        "update_kind": "release", "latest_version": "1.6.0", "latest_commit": "abcdef1",
        "commits_behind": 0, "target_ref": "v1.6.0", "release_url": None, "release_notes": None,
        "error": None,
    }


RELEASE_FILES = {
    "VERSION": "v1.6.0\n",
    "backend/requirements.txt": "fastapi==0.100\n",
    "backend/app/kept.py": "KEPT = 2\n",
}


# ---------------------------------------------------------------- the signed payload names the commit

def _payload(obj: str = SIGNED_SHA, kind: str = "commit", tag: str = "v1.6.0") -> str:
    return f"object {obj}\ntype {kind}\ntag {tag}\ntagger Tal <t@example.com> 1700000000 +0200\n\nv1.6.0\n"


def test_signed_payload_commit_is_read_from_the_tag_header():
    assert updater._signed_payload_commit(_payload()) == SIGNED_SHA
    assert updater._signed_payload_commit(_payload(kind="tree")) is None
    assert updater._signed_payload_commit(_payload(obj="not-a-sha")) is None
    # A message line that looks like a header can't override the real one
    assert updater._signed_payload_commit(_payload() + f"object {OTHER_SHA}\n") == SIGNED_SHA


def test_verify_github_release_tag_commit_returns_the_signed_commit(tmp_path: Path):
    (tmp_path / updater.RELEASE_SIGNERS_FILE).write_text("tal ssh-ed25519 AAAA\n", encoding="utf-8")
    ref = {"object": {"type": "tag", "sha": "f" * 40}}
    tag = {"verification": {"signature": "-----BEGIN SSH SIGNATURE-----", "payload": _payload()}}
    with (
        patch.object(updater, "_github_get_json", side_effect=[ref, tag]),
        patch.object(updater, "_verify_ssh_signature_payload", return_value=(True, "Good signature")),
    ):
        ok, _detail, commit = updater.verify_github_release_tag_commit(tmp_path, "v1.6.0")
    assert ok is True and commit == SIGNED_SHA

    with (
        patch.object(updater, "_github_get_json", side_effect=[ref, tag]),
        patch.object(updater, "_verify_ssh_signature_payload", return_value=(False, "bad")),
    ):
        ok, _detail, commit = updater.verify_github_release_tag_commit(tmp_path, "v1.6.0")
    assert ok is False and commit is None


def test_archive_dir_must_name_the_commit():
    assert updater._archive_dir_matches_commit("talevi83-SubBuildStudio-abcdef1", SIGNED_SHA)
    assert updater._archive_dir_matches_commit("talevi83-SubBuildStudio-abcdef12345", SIGNED_SHA)
    assert not updater._archive_dir_matches_commit("talevi83-SubBuildStudio-0123456", SIGNED_SHA)
    assert not updater._archive_dir_matches_commit("talevi83-SubBuildStudio-abc", SIGNED_SHA)
    assert not updater._archive_dir_matches_commit("SubBuildStudio-1.6.0", SIGNED_SHA)


# ---------------------------------------------------------------- download by the signed commit

def test_signed_zip_update_downloads_exactly_the_signed_commit(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SUBBUILD_REQUIRE_SIGNED_TAGS", "1")
    root = _install(tmp_path)
    urls: list[str] = []

    def fake_urlopen(req, timeout=None):
        urls.append(req.full_url)
        return _Resp(_zip_bytes(f"talevi83-SubBuildStudio-{SIGNED_SHA[:7]}", RELEASE_FILES))

    with (
        patch.object(updater, "check_for_updates", return_value=_status()),
        patch.object(updater, "verify_github_release_tag_commit", return_value=(True, "Good", SIGNED_SHA)),
        patch.object(updater, "_verify_github_tag_on_main", return_value=(True, "origin/main")) as on_main,
        patch.object(updater.urllib.request, "urlopen", side_effect=fake_urlopen),
    ):
        res = updater.apply_update(root, auto_mode=True, rebuild_frontend=False)

    assert res["updated"] is True
    assert urls == [f"https://api.github.com/repos/{updater.GITHUB_REPO}/zipball/{SIGNED_SHA}"]
    on_main.assert_called_once_with(SIGNED_SHA)  # the ancestry check is on the same commit
    assert (root / "backend" / "app" / "kept.py").read_text(encoding="utf-8") == "KEPT = 2\n"


def test_signed_zip_update_refuses_an_archive_of_another_commit(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SUBBUILD_REQUIRE_SIGNED_TAGS", "1")
    root = _install(tmp_path)
    archive = _zip_bytes(f"talevi83-SubBuildStudio-{OTHER_SHA[:7]}", {**RELEASE_FILES, "backend/app/evil.py": "X"})

    with (
        patch.object(updater, "check_for_updates", return_value=_status()),
        patch.object(updater, "verify_github_release_tag_commit", return_value=(True, "Good", SIGNED_SHA)),
        patch.object(updater, "_verify_github_tag_on_main", return_value=(True, "origin/main")),
        patch.object(updater.urllib.request, "urlopen", return_value=_Resp(archive)),
    ):
        res = updater.apply_update(root, auto_mode=True, rebuild_frontend=False)

    assert res["updated"] is False
    assert not (root / "backend" / "app" / "evil.py").exists()
    assert (root / "VERSION").read_text(encoding="utf-8") == "1.5.0\n"


def test_signature_is_checked_before_anything_else(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("SUBBUILD_REQUIRE_SIGNED_TAGS", "1")
    root = _install(tmp_path)
    with (
        patch.object(updater, "check_for_updates", return_value=_status()),
        patch.object(updater, "verify_github_release_tag_commit", return_value=(False, "no sig", None)),
        patch.object(updater, "_verify_github_tag_on_main") as on_main,
        patch.object(updater.urllib.request, "urlopen") as urlopen,
    ):
        res = updater.apply_update(root, auto_mode=True, rebuild_frontend=False)
    assert res["skipped_reason"] == "unsigned_tag"
    on_main.assert_not_called()
    urlopen.assert_not_called()


# ---------------------------------------------------------------- files a release dropped

def _run_unsigned_update(root: Path, files: dict[str, str], pip_ok: bool = True):
    def fake_extract(_tag, temp_dir: Path, timeout: float = 60.0, commit=None):
        dest = temp_dir / "extracted"
        with zipfile.ZipFile(io.BytesIO(_zip_bytes("SubBuildStudio-1.6.0", files))) as zf:
            zf.extractall(dest)
        return dest / "SubBuildStudio-1.6.0", None

    with (
        patch.object(updater, "check_for_updates", return_value=_status()),
        patch.object(updater, "_verify_github_tag_on_main", return_value=(True, "origin/main")),
        patch.object(updater, "_download_and_extract_release_zip", side_effect=fake_extract),
        patch.object(updater, "_install_backend_requirements", return_value=pip_ok),
    ):
        return updater.apply_update(root, auto_mode=True, rebuild_frontend=False)


def test_first_zip_update_writes_a_manifest_and_removes_nothing(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SUBBUILD_REQUIRE_SIGNED_TAGS", raising=False)
    root = _install(tmp_path, {"backend/app/user_plugin.py": "MINE = 1\n"})
    res = _run_unsigned_update(root, RELEASE_FILES)
    assert res["updated"] is True
    # Without a manifest nothing is known about earlier releases: no file is touched
    assert (root / "backend" / "app" / "user_plugin.py").exists()
    manifest = (root / updater.RELEASE_MANIFEST_FILE).read_text(encoding="utf-8").splitlines()
    assert manifest == sorted(RELEASE_FILES)


def test_zip_update_removes_files_the_release_dropped(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SUBBUILD_REQUIRE_SIGNED_TAGS", raising=False)
    root = _install(tmp_path, {
        "backend/app/kept.py": "KEPT = 1\n",
        "backend/app/old_stage.py": "OLD = 1\n",
        "backend/app/user_plugin.py": "MINE = 1\n",  # never part of a release: left alone
        "backend/.env": "SECRET=keep\n",
    })
    (root / updater.RELEASE_MANIFEST_FILE).write_text(
        "VERSION\nbackend/app/kept.py\nbackend/app/old_stage.py\nbackend/.env\n../outside.txt\n",
        encoding="utf-8",
    )
    (tmp_path / "outside.txt").write_text("not ours\n", encoding="utf-8")

    res = _run_unsigned_update(root, RELEASE_FILES)

    assert res["updated"] is True
    assert not (root / "backend" / "app" / "old_stage.py").exists()
    assert (root / "backend" / "app" / "user_plugin.py").exists()
    assert (root / "backend" / ".env").read_text(encoding="utf-8") == "SECRET=keep\n"  # protected
    assert (tmp_path / "outside.txt").exists()  # never outside the install
    assert (root / "backend" / "app" / "kept.py").read_text(encoding="utf-8") == "KEPT = 2\n"


def test_rollback_restores_removed_files(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SUBBUILD_REQUIRE_SIGNED_TAGS", raising=False)
    root = _install(tmp_path, {"backend/app/old_stage.py": "OLD = 1\n"})
    (root / updater.RELEASE_MANIFEST_FILE).write_text("VERSION\nbackend/app/old_stage.py\n", encoding="utf-8")
    files = {**RELEASE_FILES, "backend/requirements.txt": "fastapi==0.101\n"}

    res = _run_unsigned_update(root, files, pip_ok=False)

    assert res["skipped_reason"] == "dependency_install_failed"
    assert (root / "backend" / "app" / "old_stage.py").read_text(encoding="utf-8") == "OLD = 1\n"
    # The old manifest still describes what is installed
    assert "backend/app/old_stage.py" in (root / updater.RELEASE_MANIFEST_FILE).read_text(encoding="utf-8")
