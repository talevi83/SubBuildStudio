"""
Local Ollama status check and one-click setup (server launch and model pull; installing Ollama is up to the user).
"""
import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from app.core.executables import find_executable
from app.pipeline.gender_pretag import (
    OLLAMA_BASE_URL,
    OLLAMA_TAGS_URL,
    list_local_ollama_models_with_fit,
    pick_ollama_model,
)

logger = logging.getLogger(__name__)

RECOMMENDED_LOCAL_MODEL = "qwen2.5:7b"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download"
OLLAMA_PULL_URL = f"{OLLAMA_BASE_URL}/api/pull"

_state: Dict[str, Any] = {
    "installing": False,
    "step": None,
    "error": None,
}
_setup_task: Optional[asyncio.Task] = None


def find_ollama_bin() -> Optional[str]:
    """Locate the `ollama` executable on PATH or in standard OS install directories."""
    found = find_executable("ollama")
    if found:
        return found
    if sys.platform == "win32":
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
            Path("/opt/homebrew/bin/ollama"),
            Path("/usr/local/bin/ollama"),
        ]
    else:
        candidates = [
            Path("/usr/local/bin/ollama"),
            Path("/usr/bin/ollama"),
        ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


TupleResult = tuple[bool, List[str], Optional[str]]


async def _fetch_running_models_raw(timeout: float = 1.5) -> tuple[bool, List[Dict[str, Any]]]:
    """Return (running, raw_model_entries) from local Ollama `/api/tags`."""
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(OLLAMA_TAGS_URL)
            if resp.status_code != 200:
                return False, []
            data = resp.json()
            raw_models = (data.get("models") if isinstance(data, dict) else None) or []
            return True, [m for m in raw_models if isinstance(m, dict)]
    except Exception:
        return False, []


async def _fetch_running_models(timeout: float = 1.5) -> TupleResult:
    """Return (running, models_list, selected_model)."""
    running, raw_models = await _fetch_running_models_raw(timeout=timeout)
    if not running:
        return False, [], None
    names: List[str] = [
        str(m.get("name") or m.get("model")).strip()
        for m in raw_models
        if (m.get("name") or m.get("model"))
    ]
    selected = pick_ollama_model(raw_models)
    return True, names, selected


async def get_ollama_status() -> Dict[str, Any]:
    """Return current local Ollama installation, daemon, GPU fit, and model status."""
    binary = find_ollama_bin()
    gpu_name: Optional[str] = None
    vram_total_mb: Optional[int] = None
    cuda_available = False
    try:
        from app.core.hardware import get_hardware_info

        hw = get_hardware_info()
        gpu_name = hw.get("gpu_name")
        vram_total_mb = hw.get("vram_total_mb")
        cuda_available = bool(hw.get("cuda_available"))
    except Exception:
        pass

    vram_total_gb: Optional[float] = (
        round(float(vram_total_mb) / 1024.0, 1)
        if (cuda_available and vram_total_mb and vram_total_mb > 0)
        else None
    )

    preferred_model: Optional[str] = None
    try:
        from app.core.user_settings import load_settings

        preferred_model = load_settings().cost_saver_model
    except Exception:
        pass

    running, raw_models = await _fetch_running_models_raw(timeout=1.5)
    model_details = (
        list_local_ollama_models_with_fit(raw_models, vram_total_mb=vram_total_mb, cuda_available=cuda_available)
        if running
        else []
    )
    models = [m["name"] for m in model_details]
    auto_model = (
        pick_ollama_model(raw_models, preferred_model=None, vram_total_mb=vram_total_mb, cuda_available=cuda_available)
        if running
        else None
    )
    selected = (
        pick_ollama_model(
            raw_models,
            preferred_model=preferred_model,
            vram_total_mb=vram_total_mb,
            cuda_available=cuda_available,
        )
        if running
        else None
    )
    recommended_for_gpu = "qwen2.5:3b" if (vram_total_gb is not None and vram_total_gb < 5.0) else RECOMMENDED_LOCAL_MODEL

    return {
        "installed": bool(binary or running),
        "running": running,
        "models": models,
        "model_details": model_details,
        "auto_model": auto_model,
        "selected_model": selected,
        "recommended_model": recommended_for_gpu,
        "gpu_name": gpu_name,
        "vram_total_mb": vram_total_mb,
        "vram_total_gb": vram_total_gb,
        "cuda_available": cuda_available,
        "download_url": OLLAMA_DOWNLOAD_URL,
        "installing": bool(_state["installing"]),
        "step": _state["step"],
        "error": _state["error"],
    }


async def _ensure_server_running(binary: str) -> None:
    running, _, _ = await _fetch_running_models(timeout=1.5)
    if running:
        return

    kwargs: Dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    else:
        kwargs["start_new_session"] = True

    subprocess.Popen([binary, "serve"], **kwargs)

    for _ in range(20):
        await asyncio.sleep(0.5)
        running, _, _ = await _fetch_running_models(timeout=1.0)
        if running:
            return
    raise RuntimeError("Ollama server started but did not respond on 127.0.0.1:11434")


async def _pull_model(model: str) -> None:
    async with httpx.AsyncClient(timeout=1800.0) as client:
        resp = await client.post(
            OLLAMA_PULL_URL,
            json={"model": model, "stream": False},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Could not pull model {model}: HTTP {resp.status_code}")


def _with_tag(name: str) -> str:
    name = name.strip().lower()
    return name if ":" in name else f"{name}:latest"


def has_model(installed: List[str], model: str) -> bool:
    """Whether exactly this model (and tag) is installed. Another size of the same family
    ("qwen2.5:0.5b" for "qwen2.5:7b") or a related model ("qwen2.5-coder") doesn't count."""
    want = _with_tag(model)
    return any(_with_tag(m) == want for m in installed)


async def _run_setup_workflow(model: str) -> None:
    try:
        _state["installing"] = True
        _state["error"] = None

        binary = find_ollama_bin()
        running, _, _ = await _fetch_running_models(timeout=1.5)
        if not binary and not running:
            # Installing is left to the user on purpose: the server never downloads and runs an
            # installer script (irm | iex / curl | sh) it cannot verify.
            raise RuntimeError(
                f"Ollama is not installed. Install it from {OLLAMA_DOWNLOAD_URL}, then click the button again."
            )

        if not running:
            _state["step"] = "starting_server"
            logger.info("Starting local Ollama server...")
            await _ensure_server_running(binary)

        _, models, _selected = await _fetch_running_models(timeout=2.0)
        if not has_model(models, model):
            _state["step"] = "pulling_model"
            logger.info(f"Pulling recommended Ollama model '{model}'...")
            await _pull_model(model)

        _state["step"] = "ready"
        logger.info("Local Ollama setup completed successfully.")
    except Exception as e:
        logger.warning(f"Ollama setup failed: {e}")
        _state["error"] = str(e)
        _state["step"] = "failed"
    finally:
        _state["installing"] = False


async def start_ollama_setup(model: str = RECOMMENDED_LOCAL_MODEL) -> Dict[str, Any]:
    """Start the installed Ollama server and pull the model in the background; return the current status."""
    global _setup_task
    if not _state["installing"]:
        _state["installing"] = True
        _state["step"] = "starting"
        _state["error"] = None
        _setup_task = asyncio.create_task(_run_setup_workflow(model or RECOMMENDED_LOCAL_MODEL))
    return await get_ollama_status()
