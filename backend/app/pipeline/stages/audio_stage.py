import asyncio
import logging
from pathlib import Path
from typing import Awaitable, Callable, List, Optional
from app.core.config import settings
from app.pipeline.context import PipelineContext, PipelineCancelled
from app.pipeline.stages.base import PipelineStage, ProgressCallback
from app.core.executables import executable
from app.core.ffmpeg_safety import safe_input

logger = logging.getLogger(__name__)

# For 5.1/7.1 tracks, dialogue lives almost entirely in the centre channel. A plain
# downmix also mixes in LFE, surrounds and music, which hurts recognition, so favour FC.
_DIALOGUE_DOWNMIX = "pan=mono|c0=0.707*FC+0.35*FL+0.35*FR"

# "Tactical Comms Boost": isolate the speech band (180Hz-5.5kHz so consonants remain crisp),
# gently reduce background hiss with FFT denoising, tame PTT bursts with a compressor, then
# dynamically normalise so faint radio chatter and whispers reach a level Whisper's VAD keeps.
COMMS_AUDIO_FILTER = (
    "highpass=f=180,"
    "lowpass=f=5500,"
    "afftdn=nf=-35,"
    "acompressor=threshold=-18dB:ratio=3:attack=5:release=50,"
    "dynaudnorm=f=150:g=15:p=0.92:m=10.0"
)


def get_ffmpeg_bin() -> str:
    """Return path to ffmpeg executable."""
    return executable("ffmpeg")


def build_audio_filter(dialogue_mix: bool, comms_boost: bool) -> Optional[str]:
    """The -af chain for extraction, or None for the plain (fastest) path."""
    parts = []
    if dialogue_mix:
        parts.append(_DIALOGUE_DOWNMIX)
    if comms_boost:
        parts.append(COMMS_AUDIO_FILTER)
    return ",".join(parts) if parts else None


def _build_command(
    video_path: str,
    output_wav_path: str,
    audio_stream_index: int,
    dialogue_mix: bool,
    comms_boost: bool = False,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> List[str]:
    seek_flags: List[str] = []
    if start_time is not None and start_time > 0:
        seek_flags += ["-ss", f"{start_time:.3f}"]
    if end_time is not None:
        base = max(0.0, float(start_time or 0.0))
        seek_flags += ["-t", f"{max(0.5, float(end_time) - base):.3f}"]
    command = [
        get_ffmpeg_bin(),
        "-y",
        "-nostats",
        "-progress", "pipe:1",              # machine-readable progress on stdout
        *seek_flags,
        *safe_input(str(Path(video_path).resolve())),
        "-map", f"0:a:{audio_stream_index}",
        "-vn",
    ]
    audio_filter = build_audio_filter(dialogue_mix, comms_boost)
    if audio_filter:
        command += ["-af", audio_filter]
    command += [
        "-acodec", "pcm_s16le",             # Raw 16-bit PCM
        "-ar", "16000",                     # Whisper's native sample rate
        "-ac", "1",                         # Mono
        str(Path(output_wav_path).resolve()),
    ]
    return command


async def _run_ffmpeg(
    command: List[str],
    duration: float,
    on_percent: Optional[Callable[[float], Awaitable[None]]],
    ctx: Optional[PipelineContext],
) -> None:
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stderr_task = asyncio.ensure_future(process.stderr.read())
    last_reported = -10.0
    try:
        assert process.stdout is not None
        while True:
            line = await process.stdout.readline()
            if not line:
                break
            if ctx is not None and ctx.is_cancelled:
                process.kill()
                raise PipelineCancelled()
            key, _, value = line.decode(errors="ignore").strip().partition("=")
            if key in ("out_time_us", "out_time_ms") and duration > 0 and on_percent:
                try:
                    pct = min(99.0, int(value) / 1_000_000 / duration * 100)
                except ValueError:
                    continue
                if pct - last_reported >= 2:
                    last_reported = pct
                    await on_percent(pct)
        await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
        if not stderr_task.done():
            stderr_task.cancel()
        stderr_res = await asyncio.gather(stderr_task, return_exceptions=True)
    stderr = stderr_res[0] if stderr_res and isinstance(stderr_res[0], bytes) else b""
    if process.returncode != 0:
        error_msg = stderr.decode(errors="ignore")[-2000:] if stderr else "Unknown FFmpeg error"
        raise RuntimeError(f"FFmpeg audio extraction failed: {error_msg}")


async def extract_audio_track(
    video_path: str,
    output_wav_path: str,
    audio_stream_index: int = 0,
    channels: int = 2,
    duration: float = 0.0,
    on_percent: Optional[Callable[[float], Awaitable[None]]] = None,
    ctx: Optional[PipelineContext] = None,
    comms_boost: bool = False,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> None:
    """Extract one audio stream as 16kHz mono WAV (dialogue-focused for surround, optional comms boost)."""
    dialogue_mix = channels >= 6
    eff_duration = duration
    if start_time is not None or end_time is not None:
        lo = max(0.0, float(start_time or 0.0))
        hi = float(end_time) if end_time is not None else max(lo + 0.5, duration)
        eff_duration = max(0.5, hi - lo)
    try:
        await _run_ffmpeg(
            _build_command(video_path, output_wav_path, audio_stream_index, dialogue_mix, comms_boost, start_time, end_time),
            eff_duration, on_percent, ctx,
        )
    except RuntimeError:
        if not dialogue_mix:
            raise
        # Unusual channel layouts have no FC/FL/FR; fall back to ffmpeg's default downmix.
        logger.warning("Dialogue downmix failed; retrying with the default downmix")
        await _run_ffmpeg(
            _build_command(video_path, output_wav_path, audio_stream_index, False, comms_boost, start_time, end_time),
            eff_duration, on_percent, ctx,
        )


async def ensure_audio_extracted(
    ctx: PipelineContext,
    on_progress: Optional[ProgressCallback] = None,
) -> str:
    """Extract 16kHz mono WAV once on demand if not already present on disk."""
    if ctx.audio_wav_path and Path(ctx.audio_wav_path).is_file():
        if not getattr(ctx, "raw_audio_wav_path", None):
            ctx.raw_audio_wav_path = ctx.audio_wav_path
        ctx.dual_source_audio_deferred = False
        return ctx.audio_wav_path

    is_sliced = getattr(ctx, "range_start", None) is not None or getattr(ctx, "range_end", None) is not None
    wav_name = f"{ctx.job_id}.slice.wav" if is_sliced else f"{ctx.job_id}.wav"
    output_wav = settings.storage_dir / "audio" / wav_name
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    stream = next((s for s in ctx.audio_streams if s.index == ctx.selected_audio_stream), None)
    channels = stream.channels if stream else 2

    from app.services.smart_audio_map import resolve_audio_modes

    _, c_mode = resolve_audio_modes(
        vocal_isolation=bool(getattr(ctx, "vocal_isolation", False)),
        vocal_isolation_mode=getattr(ctx, "vocal_isolation_mode", None),
        comms_boost=bool(getattr(ctx, "comms_boost", False)),
        comms_boost_mode=getattr(ctx, "comms_boost_mode", None),
    )
    effective_global_comms = (c_mode == "on")

    async def _percent(pct: float) -> None:
        if on_progress:
            await on_progress(pct, None, None, f"Extracting audio... {pct:.0f}%", None)

    await extract_audio_track(
        video_path=ctx.video_path,
        output_wav_path=str(output_wav),
        audio_stream_index=ctx.selected_audio_stream,
        channels=channels,
        duration=ctx.duration,
        on_percent=_percent,
        ctx=ctx,
        comms_boost=effective_global_comms,
        start_time=getattr(ctx, "range_start", None),
        end_time=getattr(ctx, "range_end", None),
    )

    ctx.audio_wav_path = str(output_wav)
    ctx.raw_audio_wav_path = str(output_wav)
    ctx.dual_source_audio_deferred = False
    if on_progress:
        notes = []
        if channels >= 6:
            notes.append("dialogue-focused surround downmix")
        if effective_global_comms:
            notes.append("tactical comms boost")
        elif c_mode == "auto":
            notes.append("clean base for Smart Audio Map")
        suffix = f" ({', '.join(notes)})" if notes else ""
        await on_progress(100.0, None, None, f"Audio extraction completed{suffix}", None)
    return str(output_wav)


class AudioExtractionStage(PipelineStage):
    """Pipeline stage for extracting 16kHz mono WAV from the selected audio stream."""

    @property
    def name(self) -> str:
        return "EXTRACTING_AUDIO"

    async def _load_sdh_speakers(self, ctx: PipelineContext) -> None:
        """Non-fatally extract SDH speaker annotations from an embedded text subtitle track."""
        if not ctx.subtitle_streams or getattr(ctx, "sdh_speaker_turns", None):
            return
        from app.pipeline.embedded_tracks import extract_sdh_speaker_turns
        from app.pipeline.sdh_speakers import pick_sdh_track

        candidates = []
        sdh_track = pick_sdh_track(
            ctx.subtitle_streams,
            source_language=ctx.source_language,
            audio_streams=ctx.audio_streams,
            selected_audio_stream=ctx.selected_audio_stream,
        )
        if sdh_track is not None:
            candidates.append(sdh_track)
        emb = getattr(ctx, "embedded_subtitle_stream", None)
        if emb is not None and getattr(emb, "text_based", False) and emb not in candidates:
            candidates.append(emb)

        for track in candidates:
            try:
                turns = await extract_sdh_speaker_turns(ctx.video_path, track)
            except Exception as exc:
                logger.warning(f"Could not inspect SDH speaker track #{track.index}: {exc}")
                continue
            if turns:
                ctx.sdh_speaker_turns = turns
                ctx.sdh_speakers_track_desc = (
                    f"'{track.title}'" if track.title else f"track #{track.index} ({track.language})"
                )
                unique_names = len({t.speaker_name.lower() for t in turns})
                logger.info(
                    f"Loaded {len(turns)} SDH speaker turns ({unique_names} speakers) from "
                    f"embedded track #{track.index}"
                )
                return

    async def execute(
        self,
        ctx: PipelineContext,
        on_progress: Optional[ProgressCallback] = None,
    ) -> None:
        if on_progress:
            await on_progress(0.0, None, None, "Starting audio extraction...", None)

        dual_source_requested = bool(
            settings.enable_dual_source_pivot and getattr(ctx, "enable_dual_source_pivot", False)
        )
        if dual_source_requested and not ctx.sync_cues:
            if ctx.subtitle_streams:
                await self._load_sdh_speakers(ctx)
            ctx.dual_source_audio_deferred = True
            logger.info(
                "Dual-Source Pivot active — deferring audio WAV extraction until needed "
                "(audio sync or ASR fallback)."
            )
            if on_progress:
                await on_progress(
                    100.0,
                    None,
                    0.0,
                    "Subtitles-first mode — audio extraction skipped (will extract only if needed)",
                    None,
                )
            return

        if (
            ctx.use_embedded_subtitles
            and not dual_source_requested
            and not ctx.sync_cues
            and ctx.subtitle_streams
        ):
            from app.pipeline.embedded_tracks import pick_dialogue_track, extract_dialogue_track
            from app.utils.languages import language_code

            track = pick_dialogue_track(
                ctx.subtitle_streams,
                source_language=ctx.source_language,
                audio_streams=ctx.audio_streams,
                selected_audio_stream=ctx.selected_audio_stream,
                selected_subtitle_stream=ctx.selected_subtitle_stream,
            )
            if track:
                try:
                    dialogue_segs, onscreen_segs = await extract_dialogue_track(
                        ctx.video_path, track, duration=ctx.duration
                    )
                    if (ctx.duration or 0.0) >= 60.0:
                        min_cues = max(5, int((ctx.duration or 0.0) / 15.0))
                    else:
                        min_cues = max(2, int((ctx.duration or 0.0) / 15.0))
                    if len(dialogue_segs) >= min_cues:
                        ctx.embedded_dialogue_segments = dialogue_segs
                        ctx.embedded_subtitle_stream = track
                        if onscreen_segs:
                            ctx.onscreen_segments.extend(onscreen_segs)
                        track_lang = language_code(track.language) or track.language
                        if track_lang and track_lang.lower() not in ("und", "unknown", "none", "auto"):
                            ctx.detected_language = track_lang
                        elif not ctx.detected_language or ctx.detected_language.lower() in ("auto", "none"):
                            ctx.detected_language = "en"
                        track_desc = f"'{track.title}'" if track.title else f"track #{track.index} ({track.language})"
                        if not ctx.supplement_with_whisper and not getattr(ctx, "enable_diarization", False):
                            await self._load_sdh_speakers(ctx)
                            logger.info(
                                f"Using embedded dialogue subtitle track #{track.index} "
                                f"({track.title or track.language}, {len(dialogue_segs)} cues). "
                                "Skipping audio extraction."
                            )
                            if on_progress:
                                await on_progress(
                                    100.0,
                                    None,
                                    0.0,
                                    f"Extracted {len(dialogue_segs)} cues from embedded {track_desc} — audio extraction skipped",
                                    None,
                                )
                            return
                        else:
                            logger.info(
                                f"Extracted {len(dialogue_segs)} cues from embedded {track_desc}. "
                                "Continuing audio extraction to run Whisper for missing speech recovery."
                            )
                except Exception as e:
                    logger.warning(f"Could not extract embedded dialogue track #{track.index}: {e}")

        if ctx.subtitle_streams and not ctx.sync_cues:
            await self._load_sdh_speakers(ctx)

        await ensure_audio_extracted(ctx, on_progress=on_progress)
