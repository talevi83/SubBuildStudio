"""Technical details for a problem report: version, system, GPU, settings and the end of the log.

The user sees every word before anything leaves the computer (the report is opened as a GitHub
issue in their browser, or copied by them). Even so, the text is scrubbed first: API keys, tokens,
the session token, e-mail addresses and the user's name in folder paths never appear in it.
"""
from __future__ import annotations

import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

LOG_LINES = 60
LOG_CHARS = 5000

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),                       # Google API keys
    re.compile(r"sk-(?:or-v1-|ant-|proj-)?[A-Za-z0-9_\-]{16,}"),  # OpenAI / Anthropic / OpenRouter keys
    re.compile(r"hf_[A-Za-z0-9]{20,}"),                           # Hugging Face tokens
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),                    # GitHub tokens
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/\-]{12,}=*"),
    re.compile(r"(?i)((?:api[_-]?key|token|secret|password|authorization|x-goog-api-key)[\"']?\s*[=:]\s*[\"']?)[^\s\"'&,;]{6,}"),
    re.compile(r"(?i)([?&](?:key|token|access_token)=)[^&\s]+"),
]
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_USER_DIRS = re.compile(r"(?i)((?:[a-z]:)?[\\/](?:users|home)[\\/])[^\\/\s\"']+")


def redact_secrets(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Remove API keys and tokens from `text` (and nothing else: paths and names stay readable).
    Also used by every log handler, so a key in a request URL never reaches a log file."""
    out = text or ""
    for secret in extra_secrets or ():
        if secret and len(secret) >= 8:
            out = out.replace(secret, "<redacted>")
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "<redacted>", out)
    return out


def redact(text: str, extra_secrets: Optional[List[str]] = None) -> str:
    """Remove secrets, e-mail addresses and the user name in paths from `text`."""
    out = redact_secrets(text, extra_secrets)
    out = _EMAIL.sub("<email>", out)
    home = str(Path.home())
    if len(home) > 3:
        out = out.replace(home, "~")
    out = _USER_DIRS.sub(lambda m: m.group(1) + "<user>", out)
    return out


def _known_secrets() -> List[str]:
    """Secrets this app holds, removed even if no pattern would catch them."""
    secrets: List[str] = []
    try:
        from app.core.auth import SESSION_TOKEN

        secrets.append(SESSION_TOKEN)
    except Exception:
        pass
    try:
        from app.core.provider_keys import PROVIDERS, resolve_all_keys_for_provider

        for provider in PROVIDERS:
            secrets.extend(k.api_key for k in resolve_all_keys_for_provider(provider) if k.api_key)
    except Exception:
        pass
    return secrets


def log_tail(lines: int = LOG_LINES, max_chars: int = LOG_CHARS) -> str:
    from app.core.job_logging import server_log_path

    try:
        with open(server_log_path(), "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 256 * 1024))
            text = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    tail = "\n".join(text.splitlines()[-lines:])
    return tail[-max_chars:]


def _install_kind() -> str:
    from app.core.updater import get_repo_root, installer_kind

    root = get_repo_root()
    kind = installer_kind(root)
    if kind:
        return f"{kind} installer"
    return "git checkout" if (root / ".git").exists() else "release zip"


def collect() -> Dict[str, Any]:
    """The facts a bug report needs (no secrets, no subtitles)."""
    from app.core.hardware import get_hardware_info
    from app.core.provider_keys import PROVIDERS, is_provider_configured
    from app.core.updater import get_current_version_info

    info: Dict[str, Any] = {}
    try:
        version = get_current_version_info()
        info["version"] = version.get("current_version")
        info["commit"] = version.get("current_commit")
    except Exception:
        info["version"] = "unknown"
    try:
        info["install"] = _install_kind()
    except Exception:
        info["install"] = "unknown"
    info["os"] = f"{platform.system()} {platform.release()} ({platform.machine()})"
    info["python"] = sys.version.split()[0]
    try:
        hw = get_hardware_info()
        gpu = hw.get("gpu_name") or "none"
        vram = hw.get("vram_total_mb")
        info["gpu"] = f"{gpu}" + (f", {vram} MB" if vram else "") + (" (CUDA)" if hw.get("cuda_available") else "")
        info["cpu_count"] = hw.get("cpu_count")
        info["whisperx"] = bool(hw.get("whisperx_available"))
    except Exception:
        info["gpu"] = "unknown"
    try:
        info["ai_providers"] = [p for p in PROVIDERS if is_provider_configured(p)] or ["none"]
    except Exception:
        info["ai_providers"] = ["unknown"]
    try:
        from app.core.user_settings import load_settings

        s = load_settings()
        info["models"] = {task: f"{getattr(s, task).provider}/{getattr(s, task).model}"
                          for task in ("translation", "glossary", "vision")}
    except Exception:
        pass
    return info


def report_text() -> str:
    """The details block of an issue, scrubbed."""
    info = collect()
    lines = [
        f"- Version: {info.get('version')} ({info.get('install')})" + (f", commit {info['commit']}" if info.get("commit") else ""),
        f"- OS: {info.get('os')}, Python {info.get('python')}",
        f"- GPU: {info.get('gpu')}" + (f", {info['cpu_count']} CPU threads" if info.get("cpu_count") else ""),
        f"- AI providers: {', '.join(info.get('ai_providers') or [])}",
    ]
    if info.get("models"):
        lines.append("- Models: " + ", ".join(f"{k} {v}" for k, v in info["models"].items()))
    tail = log_tail()
    if tail:
        lines += ["", "<details><summary>Recent server log</summary>", "", "```", tail, "```", "</details>"]
    return redact("\n".join(lines), extra_secrets=_known_secrets())
