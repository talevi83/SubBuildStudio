"""An earlier upload offered for reuse must survive the deletion of another project that used it,
until the browser has created the new project (the gap between /upload/existing and POST /jobs)."""
from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import pytest

from app.core import housekeeping
from app.core.housekeeping import delete_upload_if_unused, is_upload_reserved, reserve_upload, uploads_dir

pytestmark = pytest.mark.api


def _upload(content: bytes = b"same video bytes") -> Path:
    path = uploads_dir() / f"{uuid.uuid4().hex[:8]}_Clip.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_reserved_upload_is_not_deleted_until_the_reservation_ends(client, monkeypatch):
    path = _upload()
    reserve_upload(path)
    assert is_upload_reserved(path)
    assert delete_upload_if_unused(str(path)) is False
    assert path.exists()

    clock = [housekeeping.time.monotonic() + housekeeping.UPLOAD_RESERVATION_SECONDS + 1]
    monkeypatch.setattr(housekeeping.time, "monotonic", lambda: clock[0])
    assert not is_upload_reserved(path)
    assert delete_upload_if_unused(str(path)) is True
    assert not path.exists()


def test_unreserved_unused_upload_is_still_deleted(client):
    path = _upload(b"another")
    assert delete_upload_if_unused(str(path)) is True
    assert not path.exists()


def test_offering_an_existing_upload_reserves_it(client):
    content = f"video {uuid.uuid4().hex}".encode()
    path = _upload(content)
    name = path.name.split("_", 1)[1]
    res = client.get(
        "/api/media/upload/existing",
        params={"name": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()},
    )
    assert res.status_code == 200
    # The fake bytes can't be probed, so no probe comes back - but the copy is kept for the new project
    assert is_upload_reserved(path)
