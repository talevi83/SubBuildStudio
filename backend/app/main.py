import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from app.core import compat as _compat  # noqa: F401  (applies PyAV/faster-whisper compatibility shim)

import math

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.core.config import settings
from app.core.auth import SESSION_TOKEN, TOKEN_GENERATED, SessionTokenGuard, bootstrap_path
from app.core.request_guard import CrossSiteRequestGuard
from app.core.security_headers import SecurityHeadersMiddleware
from app.core.upload_limits import UploadLimitGuard
from app.core.database import init_db
from app.core.housekeeping import cleanup_storage, uploads_dir
from app.core.ws_manager import ws_manager
from app.core.updater import read_version_file
from app.api import routes_system, routes_media, routes_jobs, routes_export, routes_settings, routes_glossary, routes_storage, routes_history
from app.api import routes_creator, routes_projects, routes_translation_memory, routes_watch
from app.pipeline.orchestrator import recover_interrupted_jobs, resume_queued_jobs

from app.core.job_logging import setup_logging

setup_logging()
logger = logging.getLogger("subbuild")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    logger.info("Initializing SubBuild Studio Database...")
    try:
        from app.core.db_backup import apply_pending_restore

        apply_pending_restore()  # a restore chosen in Settings, before anything opens the database
    except Exception as e:
        logger.error(f"Could not restore the database backup: {e}")
    init_db()
    try:
        from app.core.provider_keys import encrypt_vault_at_rest

        encrypt_vault_at_rest()
    except Exception as e:  # never block startup; the vault keeps working unencrypted
        logger.warning(f"Could not encrypt the key vault: {e}")
    try:
        from app.core.provider_keys import migrate_env_google_key

        migrate_env_google_key()  # GEMINI_API_KEY out of the plain-text .env, into the vault
    except Exception as e:  # never block startup; the key keeps working from .env
        logger.warning(f"Could not move GEMINI_API_KEY into the key vault: {e}")
    try:
        from app.core.job_logging import scrub_existing_logs

        scrubbed = scrub_existing_logs()
        if scrubbed:
            logger.info(f"Removed API keys from {scrubbed} old log file(s)")
    except Exception as e:
        logger.warning(f"Could not scrub old log files: {e}")
    recovered = recover_interrupted_jobs()
    if recovered:
        logger.warning(f"Recovered {recovered} job(s) interrupted by a restart.")
    resume_queued_jobs()  # projects that were waiting in the queue start again
    try:
        cleanup_storage()
    except Exception as e:  # never block startup on housekeeping
        logger.warning(f"Storage cleanup failed: {e}")
    from app.core.provider_keys import is_provider_configured

    logger.info(f"SubBuild Studio backend initialized. Gemini configured: {is_provider_configured('google')}")
    discovery_task = None
    if os.environ.get("SUBBUILD_OFFLINE_DISCOVERY") != "1":
        async def _startup_discover():
            try:
                from app.core.model_discovery import ensure_initial_discovery

                await ensure_initial_discovery(force=True)
            except Exception as exc:
                logger.info(f"Startup model discovery skipped: {exc}")

        import asyncio
        discovery_task = asyncio.create_task(_startup_discover())
    if TOKEN_GENERATED:
        # Started without the launcher / run scripts (e.g. plain uvicorn): this link is the only
        # way into the studio. Printed, not logged, so the token never lands in server.log.
        host = "localhost" if settings.host in ("0.0.0.0", "127.0.0.1", "::", "[::]") else settings.host
        print(f"\n  Open SubBuild Studio: http://{host}:{settings.port}{bootstrap_path(SESSION_TOKEN)}\n", flush=True)
    from app.core.watch_folders import watch_service

    if os.environ.get("SUBBUILD_DISABLE_WATCH") != "1":
        watch_service.start()  # new videos in watch folders become projects
    backup_task = None
    if os.environ.get("SUBBUILD_DISABLE_DB_BACKUP") != "1":
        import asyncio as _asyncio

        from app.core.db_backup import run_periodic_backups

        backup_task = _asyncio.create_task(run_periodic_backups())
    yield
    if backup_task is not None:
        backup_task.cancel()
    await watch_service.stop()
    if discovery_task is not None and not discovery_task.done():
        discovery_task.cancel()
    logger.info("Shutting down SubBuild Studio backend...")
    from app.core.video_embed import shutdown_embeds
    await shutdown_embeds()


app = FastAPI(
    title="SubBuild Studio API",
    description="Professional local video subtitling, transcription & translation pipeline.",
    version=read_version_file(),
    lifespan=lifespan,
)

def _json_safe(value):
    """NaN / Infinity can't be written as JSON; show them as text (e.g. the rejected input)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
    # FastAPI's own handler echoes the rejected input, which fails to serialize for NaN/Infinity (500)
    return JSONResponse(status_code=422, content={"detail": _json_safe(jsonable_encoder(exc.errors()))})


# Innermost: oversized uploads are refused from their Content-Length, before Starlette spools
# the body to disk (only reached by requests that passed the session and CSRF checks).
app.add_middleware(UploadLimitGuard, uploads_dir=uploads_dir)

# CSRF: CORS can't stop a website from *sending* simple POSTs / opening a WebSocket to
# 127.0.0.1, so state-changing requests from untrusted origins are rejected here.
# Added early = inner, so CORS preflights and the Host check run before it.
app.add_middleware(CrossSiteRequestGuard, allowed_origins=settings.trusted_origins)

# CORS: only allow the studio's own origin (plus the Vite dev server with SUBBUILD_DEV=1).
# A wildcard origin would let any website the user visits drive this API, which can read
# arbitrary local files via job creation + streaming.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.trusted_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Session token: being able to reach 127.0.0.1:8000 is not enough to use the API (any local
# program, another Windows account, or the LAN with HOST=0.0.0.0). Runs right after the Host check.
app.add_middleware(SessionTokenGuard)

# Reject requests whose Host header isn't this machine. Without this, a malicious website
# could use DNS rebinding to reach the API (which can read any local file) via the browser.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts)

# Outermost: every response, including 400/401/403 refusals, gets the anti-framing and
# no-sniff headers (clickjacking protection for the browser mode).
app.add_middleware(SecurityHeadersMiddleware)

# Register API routers
app.include_router(routes_system.router)
app.include_router(routes_system.config_router)
app.include_router(routes_media.router)
app.include_router(routes_jobs.router)
app.include_router(routes_export.router)
app.include_router(routes_settings.router)
app.include_router(routes_glossary.router)
app.include_router(routes_storage.router)
app.include_router(routes_history.router)
app.include_router(routes_translation_memory.router)
app.include_router(routes_creator.router)
app.include_router(routes_watch.router)
app.include_router(routes_projects.router)


@app.websocket("/ws/jobs/{job_id}")
async def websocket_job_endpoint(websocket: WebSocket, job_id: str):
    """Real-time WebSocket connection endpoint for live progress and segment streaming."""
    await ws_manager.connect(job_id, websocket)
    try:
        while True:
            # Keep listener active; clients can send keepalive pings
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(job_id, websocket)
    except Exception:
        ws_manager.disconnect(job_id, websocket)



def _google_configured() -> bool:
    from app.core.provider_keys import is_provider_configured

    return is_provider_configured("google")


class NoCacheIndexStaticFiles(StaticFiles):
    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        if path in ("", ".", "index.html") or response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response


# If production frontend build exists, serve it; otherwise provide API root
# The desktop launcher (packaged exe) points this at its bundled copy
frontend_dist = Path(os.environ.get("SUBBUILD_FRONTEND_DIST")
                     or Path(__file__).resolve().parent.parent.parent / "frontend" / "dist")
if frontend_dist.is_dir():
    app.mount("/", NoCacheIndexStaticFiles(directory=str(frontend_dist), html=True), name="static")
else:
    @app.get("/")
    def root():
        return {
            "status": "online",
            "app": "SubBuild Studio API",
            "gemini_configured": _google_configured(),
        }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
