export type JobStatus =
  | 'IDLE'
  | 'QUEUED'
  | 'PROBING'
  | 'EXTRACTING_AUDIO'
  | 'DUAL_SOURCE_SYNC'
  | 'VOCAL_ISOLATION'
  | 'TRANSCRIBING'
  | 'DIARIZING'
  | 'SCANNING_ONSCREEN'
  | 'REFINING'
  | 'TRANSLATING'
  | 'SYNCING'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED';

export type TranscriptionProvider = 'faster_whisper' | 'whisperx';
export type AudioProcessingMode = 'off' | 'auto' | 'on';
export type OcrSourceMode = 'auto' | 'pgs' | 'video_frames';
export type PgsOcrMode = 'vision_batch' | 'local';

export const ACTIVE_STATUSES: JobStatus[] = [
  'IDLE',
  'QUEUED',
  'PROBING',
  'EXTRACTING_AUDIO',
  'DUAL_SOURCE_SYNC',
  'VOCAL_ISOLATION',
  'TRANSCRIBING',
  'DIARIZING',
  'SCANNING_ONSCREEN',
  'REFINING',
  'TRANSLATING',
  'SYNCING',
];

export const isActiveStatus = (status?: JobStatus | null) =>
  !!status && ACTIVE_STATUSES.includes(status);

export interface AudioStreamInfo {
  index: number;
  codec_name: string;
  channels: number;
  channel_layout?: string;
  sample_rate?: string;
  language?: string;
  title?: string;
}

export interface SubtitleStreamInfo {
  index: number;
  stream_index?: number | null;
  subtitle_index?: number;
  codec_name: string;
  language?: string;
  title?: string | null;
  forced: boolean;
  default: boolean;
  is_forced?: boolean;
  is_default?: boolean;
  hearing_impaired?: boolean;
  is_sdh?: boolean;
  text_based: boolean;
  is_pgs?: boolean;
}

export type SegmentType = 'DIALOGUE' | 'COMMS' | 'ON_SCREEN' | 'FOREIGN';
export type OnscreenPosition = 'top_center' | 'top_left' | 'top_right' | 'middle_left' | 'middle_right';
export type ProblemFilter =
  | 'NONE'
  | 'ALL_PROBLEMS'
  | 'UNTRANSLATED'
  | 'LATIN_LEFTOVER'
  | 'HIGH_CPS'
  | 'UNCERTAIN_ADDRESSEE';

export interface VideoStreamInfo {
  codec_name: string;
  width?: number;
  height?: number;
  fps?: string;
  duration?: string;
}

export interface ProbeResponse {
  file_path: string;
  file_name: string;
  file_size: number;
  duration: number;
  format_name: string;
  is_upload?: boolean;
  video_streams: VideoStreamInfo[];
  audio_streams: AudioStreamInfo[];
  subtitle_streams?: SubtitleStreamInfo[];
  has_pgs_subtitles?: boolean;
  has_sdh_subtitles?: boolean;
}

export interface WordTiming {
  w: string;
  s: number;
  e: number;
}

export interface SpeakerProfile {
  label: string;
  gender: 'male' | 'female' | 'unknown';
  color: string;
  character_name?: string | null;
  confidence?: 'high' | 'medium' | 'low' | null;
  evidence?: string | null;
}

/** Who a dialogue line is spoken to, as resolved by the app or set by the user. */
export interface AddresseeInfo {
  gender: 'male' | 'female' | 'mixed' | 'unknown';
  number: 'singular' | 'plural' | 'unknown';
  /** SPEAKER_XX of the listener, when they are one of the job's speakers */
  target?: string | null;
  label?: string | null;
  /** 0–1; below 0.75 the translator was not told the listener as a fact */
  confidence: number;
  /** manual | plural | vocative | honorific | reply | dyad | turn | carry | local_ai | unresolved */
  source: string;
  /** Set by the user: later translations keep it */
  locked?: boolean;
  /** The 2nd-person form the translation was written with */
  used?: 'm' | 'f' | 'pl' | null;
}

export interface SubtitleSegment {
  id?: number;
  job_id: string;
  index: number;
  start_time: number;
  end_time: number;
  original_text: string;
  translated_text?: string | null;
  translation_failed?: boolean;
  segment_type?: SegmentType;
  confidence?: number;
  cps?: number;
  words?: WordTiming[] | null;
  speaker?: string | null;
  addressee?: AddresseeInfo | null;
}

export interface GlossaryCharacter {
  name: string;
  target_name?: string;
  gender: string;
  notes?: string;
  speaker_id?: string;
}

export interface Glossary {
  summary?: string;
  characters?: GlossaryCharacter[];
  terms?: { source: string; translation: string; notes?: string }[];
  register_notes?: string;
}

export interface Job {
  id: string;
  video_path: string;
  file_name: string;
  file_size?: number;
  is_upload?: boolean;
  /** Whether the video is on this computer (single-project responses only) */
  video_available?: boolean | null;
  status: JobStatus;
  current_stage?: string | null;
  progress_percent: number;
  stage_progress_percent?: number | null;
  speed_factor?: number | null;
  eta_seconds?: number | null;
  error_message?: string | null;
  warning_message?: string | null;
  video_duration?: number | null;
  audio_streams: AudioStreamInfo[];
  subtitle_streams?: SubtitleStreamInfo[];
  has_pgs_subtitles?: boolean;
  has_sdh_subtitles?: boolean;
  selected_audio_stream: number;
  transcription_provider?: TranscriptionProvider;
  whisper_model: string;
  vocal_isolation?: boolean;
  vocal_isolation_mode?: AudioProcessingMode;
  source_language?: string | null;
  detected_language?: string | null;
  vad_filter: boolean;
  condition_on_previous_text?: boolean;
  initial_prompt?: string | null;
  comms_boost: boolean;
  comms_boost_mode?: AudioProcessingMode;
  high_speech_sensitivity?: boolean;
  use_embedded_subtitles?: boolean;
  selected_subtitle_stream?: number | null;
  supplement_with_whisper?: boolean;
  detect_onscreen_text: boolean;
  ocr_source_mode?: OcrSourceMode;
  selected_pgs_stream?: number | null;
  pgs_forced_only?: boolean;
  pgs_ocr_mode?: PgsOcrMode;
  onscreen_sensitivity?: number;
  allow_onscreen_overlap?: boolean;
  onscreen_position?: OnscreenPosition;
  convert_to_metric?: boolean;
  remove_sdh_speakers?: boolean;
  skip_end_credits?: boolean;
  enable_diarization?: boolean;
  speakers?: Record<string, SpeakerProfile> | null;
  auto_save_srt?: boolean;
  enable_translation: boolean;
  target_language: string;
  gemini_model: string;
  context_notes?: string | null;
  glossary_profile?: string | null;
  glossary?: Glossary | null;
  usage?: JobUsage | null;
  segment_count: number;
  failed_translation_count: number;
  /** 'sync' = the user's own subtitle file re-timed to the video */
  job_kind?: 'transcribe' | 'sync';
  sync_file_name?: string | null;
  sync_report?: SyncReport | null;
  enable_dual_source_pivot?: boolean;
  dual_source_report?: Record<string, unknown> | null;
  segments: SubtitleSegment[];
  created_at: string;
  updated_at: string;
}

export interface WebSocketEventPayload {
  event:
    | 'STAGE_PROGRESS'
    | 'SEGMENT_CREATED'
    | 'SEGMENTS_REFINED'
    | 'BATCH_TRANSLATED'
    | 'JOB_COMPLETED'
    | 'JOB_FAILED'
    | 'JOB_CANCELLED'
    /** The extra target languages of a finished project became new projects (their ids) */
    | 'LANGUAGE_COPIES_CREATED';
  job_id: string;
  job_ids?: string[];
  stage?: string;
  progress_percent: number;
  stage_progress_percent?: number | null;
  speed_factor?: number | null;
  eta_seconds?: number | null;
  segment?: SubtitleSegment | null;
  segments_batch?: SubtitleSegment[] | null;
  message?: string | null;
  usage?: JobUsage | null;
}

export interface HardwareInfo {
  cuda_available: boolean;
  device_count: number;
  gpu_name?: string | null;
  vram_total_mb?: number | null;
  vram_free_mb?: number | null;
  cpu_count: number;
  recommended_device: string;
  recommended_compute_type: string;
  /** Linux AppImage: an NVIDIA card is there, but its CUDA libraries are not downloaded yet */
  gpu_libs_missing?: boolean;
  whisperx_available?: boolean;
  vocal_isolation_available?: boolean;
}

/** The Linux AppImage's optional NVIDIA libraries (GET /api/system/gpu-libs) */
export interface GpuLibsStatus {
  supported: boolean;
  installed: boolean;
  installing: boolean;
  error?: string | null;
  download_size_mb: number;
}

export interface UpdateStatus {
  current_version: string;
  current_commit: string;
  branch: string;
  update_available: boolean;
  update_kind?: 'release' | 'commit' | null;
  latest_version: string;
  latest_commit: string;
  commits_behind: number;
  target_ref?: string | null;
  release_url?: string | null;
  release_notes?: string | null;
  /** 'windows' / 'macos' / 'linux' for a copy installed with the installer / app / AppImage: it updates by a new download */
  installer?: 'windows' | 'macos' | 'linux' | null;
  /** Direct link to that installer in the release (missing until the release build attached it) */
  download_url?: string | null;
  error?: string | null;
}

export interface UpdateApplyResponse {
  updated: boolean;
  previous_version: string;
  new_version: string;
  new_commit: string;
  requirements_updated: boolean;
  frontend_rebuilt: boolean;
  restart_required: boolean;
  skipped_reason?: string | null;
  message: string;
}

export interface SystemInfo {
  is_gemini_configured: boolean;
  is_ai_configured?: boolean;
  masked_api_key?: string | null;
  gemini_model: string;
  gemini_models: string[];
  providers?: Record<string, ProviderSummary>;
  transcription_providers?: TranscriptionProvider[];
  whisperx_available?: boolean;
  vocal_isolation_available?: boolean;
  pgs_local_ocr_available?: boolean;
  whisper_default_model: string;
  whisper_models: string[];
  max_cps_warning: number;
  hardware: HardwareInfo;
  version?: string;
  update?: UpdateStatus | null;
  dual_source_pivot_enabled?: boolean;
}

export interface ApiKeyStatus {
  is_gemini_configured: boolean;
  masked_api_key?: string | null;
}

/** One line of a subtitle file the user wants synced (as parsed by the server). */
export interface SyncCue {
  start: number;
  end: number;
  text: string;
  /** 'top' = placed at the top of the picture in the file (signs, titles) */
  position: 'top' | 'bottom';
  /** 'sound' = a hearing-impaired description such as [door slams] */
  kind: 'speech' | 'sound';
}

export interface ParsedSubtitles {
  file_name: string;
  format: string;
  encoding: string;
  language: string;
  cue_count: number;
  first_start: number;
  last_end: number;
  top_count: number;
  sound_count: number;
  cues: SyncCue[];
}

export type SyncMethod = 'text' | 'gemini' | 'screen' | 'burned_in' | 'embedded' | 'speech';

export interface SyncReport {
  file_name?: string;
  language?: string;
  spoken_language?: string;
  lines?: number;
  matching?: string;
  frame_rate?: string;
  offset?: number;
  jump_count?: number;
  reference?: { source: 'embedded' | 'burned_in' | null; detail?: string };
  methods?: Partial<Record<SyncMethod | 'low_confidence', number>>;
}

export type IngestMode = 'transcribe' | 'sync';

export interface JobConfig {
  selected_audio_stream: number;
  transcription_provider?: TranscriptionProvider;
  whisper_model: string;
  vocal_isolation?: boolean;
  vocal_isolation_mode?: AudioProcessingMode;
  source_language: string;
  vad_filter: boolean;
  condition_on_previous_text?: boolean;
  initial_prompt?: string;
  comms_boost: boolean;
  comms_boost_mode?: AudioProcessingMode;
  high_speech_sensitivity?: boolean;
  use_embedded_subtitles?: boolean;
  selected_subtitle_stream?: number | null;
  supplement_with_whisper?: boolean;
  detect_onscreen_text: boolean;
  ocr_source_mode?: OcrSourceMode;
  selected_pgs_stream?: number | null;
  pgs_forced_only?: boolean;
  pgs_ocr_mode?: PgsOcrMode;
  onscreen_sensitivity?: number;
  allow_onscreen_overlap?: boolean;
  onscreen_position?: OnscreenPosition;
  convert_to_metric?: boolean;
  remove_sdh_speakers?: boolean;
  skip_end_credits?: boolean;
  enable_diarization?: boolean;
  auto_save_srt?: boolean;
  enable_translation: boolean;
  target_language: string;
  /** More target languages: when the run ends, a translated copy of the project per language */
  extra_target_languages?: string[];
  gemini_api_key_override?: string;
  context_notes?: string;
  /** Series glossary shared between episodes (saved by name) */
  glossary_profile?: string;
  /** Embedded Dual-Source (EN + AR) pivot mode */
  enable_dual_source_pivot?: boolean;
  dual_source_en_srt?: string | null;
  dual_source_ar_srt?: string | null;
  dual_source_fallback_languages?: string[];
  dual_source_smart_asr_fallback?: boolean;
}

export interface RetranslateOptions {
  only_failed?: boolean;
  target_language?: string;
  gemini_model?: string;
  context_notes?: string;
  gemini_api_key_override?: string;
  rebuild_glossary?: boolean;
  /** Translate only these rows (segment ids), optionally with a note about who speaks to whom */
  segment_ids?: number[];
  thinking?: ThinkingLevel;
  speaker_gender?: Gender | null;
  addressee_gender?: Gender | null;
  hint?: string;
  remember_hint?: boolean;
}

export type Gender = 'male' | 'female' | 'group';

export type RerunStageName =
  | 'SCANNING_ONSCREEN'
  | 'TRANSCRIBING'
  | 'DIARIZING'
  | 'REFINING'
  | 'TRANSLATING';

export interface WaveformRange {
  start: number;
  end: number;
}

export interface RerunStageOptions {
  stage: RerunStageName;
  start_time?: number | null;
  end_time?: number | null;
  onscreen_sensitivity?: number;
  scan_burned_subtitles?: boolean;
  force_vision?: boolean;
  ocr_source_mode?: OcrSourceMode;
  selected_pgs_stream?: number | null;
  pgs_forced_only?: boolean;
  pgs_ocr_mode?: PgsOcrMode;
  auto_translate?: boolean;
  whisper_model?: string;
  transcription_provider?: TranscriptionProvider;
  vocal_isolation_mode?: AudioProcessingMode;
  comms_boost_mode?: AudioProcessingMode;
  high_speech_sensitivity?: boolean;
  min_speakers?: number;
  max_speakers?: number;
  gemini_model?: string;
  thinking?: ThinkingLevel;
  rebuild_glossary?: boolean;
  gemini_api_key_override?: string;
}

export type SegmentPatch = Partial<
  Pick<SubtitleSegment, 'start_time' | 'end_time' | 'original_text' | 'translated_text' | 'speaker'>
> & {
  addressee_gender?: string | null;
};

export interface BulkSaveItemResult {
  job_id: string;
  file_name: string;
  saved: boolean;
  path?: string | null;
  reason?: string | null;
  /** A subtitle file with this name is already next to the video (not replaced without asking) */
  exists?: boolean;
}

export interface BulkSaveNextToVideoResult {
  saved_count: number;
  skipped_count: number;
  items: BulkSaveItemResult[];
}

export type StorageCategoryId = 'temp' | 'cache' | 'logs' | 'exports' | 'uploads' | 'jobs';

export interface StorageReport {
  categories: { id: StorageCategoryId; bytes: number; count: number }[];
  database_bytes: number;
}

export interface StorageCleanResult {
  freed_bytes: number;
  removed: Record<string, { bytes: number; count: number }>;
}

export interface SpeakerGuess {
  speaker_gender: Gender | null;
  addressee_gender: Gender | null;
  explanation: string;
}

export interface QAIssue {
  segment_id: number;
  index: number;
  kind: 'latin' | 'name' | 'term' | 'agreement' | 'missing' | 'overlap' | 'timing';
  message: string;
}

export interface SegmentsChange {
  changed: number;
  retimed: boolean;
  message?: string | null;
  /** The line POST /segments added */
  created_id?: number | null;
  segments: SubtitleSegment[];
}

/** A subtitle line the user adds by hand. */
export interface SegmentCreate {
  start_time: number;
  end_time: number;
  original_text: string;
  translated_text?: string | null;
  segment_type?: SegmentType;
  speaker?: string | null;
}

/** Where the "add a line" dialog opens: at a time (the playhead), or right after a line. */
export interface InsertDraft {
  time: number;
  afterId?: number;
}

export const RTL_LANGUAGES = ['hebrew', 'arabic', 'persian', 'farsi', 'urdu', 'yiddish', 'he', 'ar', 'fa', 'ur', 'yi'];
export const isRtlLanguage = (lang?: string | null) =>
  !!lang && RTL_LANGUAGES.includes(lang.trim().toLowerCase());

// ---------------------------------------------------------------------------
// Settings, model catalog, pricing
// ---------------------------------------------------------------------------

export type AIProvider = 'google' | 'openai' | 'anthropic' | 'openrouter' | 'ollama';
export type ThinkingLevel = 'default' | 'off' | 'minimal' | 'low' | 'medium' | 'high';
export type MediaResolution = 'low' | 'medium' | 'high';

export interface ProviderKeyRecord {
  id: string;
  provider: AIProvider;
  label: string;
  masked_key?: string | null;
  has_key: boolean;
  base_url?: string | null;
  is_default: boolean;
  source: 'vault' | 'env' | string;
  created_at?: string | null;
  verified_at?: string | null;
  last_error?: string | null;
  discovered_count?: number | null;
}

export interface ProviderSummary {
  provider: AIProvider;
  configured: boolean;
  key_count: number;
  default_key_id?: string | null;
  masked_default_key?: string | null;
  default_base_url?: string | null;
  discovered?: boolean;
}

export interface GeminiCallSettings {
  provider?: AIProvider;
  model: string;
  key_id?: string | null;
  thinking: ThinkingLevel;
  /** Flex service tier: half price, slower, falls back to Standard when Google is busy */
  flex?: boolean;
}

export interface WatchFolder {
  id: string;
  path: string;
  enabled: boolean;
  exists: boolean;
  config: Partial<JobConfig>;
  created_at: string;
  recent: { file_name: string; job_id: string | null; at: string | null; error?: string | null }[];
}

export interface CreatorPack {
  language: string;
  titles: string[];
  description: string;
  hashtags: string[];
  chapters: { start: number; time: string; title: string }[];
  shorts: { start: number; end: number; time: string; title: string; hook: string }[];
  generated_at?: string;
  from_translation: boolean;
}

export interface TranslationMemoryStats {
  enabled: boolean;
  total: number;
  pairs: { source_lang: string; target_lang: string; count: number }[];
}

export interface AppSettings {
  translation: GeminiCallSettings;
  glossary: GeminiCallSettings;
  vision: GeminiCallSettings;
  vision_media_resolution: MediaResolution;
  onscreen_frame_max_width?: number;
  onscreen_position?: OnscreenPosition;
  convert_to_metric?: boolean;
  remove_sdh_speakers?: boolean;
  skip_end_credits?: boolean;
  cost_saver_mode?: boolean;
  cost_saver_model?: string | null;
  translation_batch_size?: number | null;
}

export interface CatalogModel {
  id: string;
  provider?: AIProvider;
  label: string;
  family: string;
  preview: boolean;
  available?: boolean;
  key_ids?: string[];
  is_local?: boolean;
  param_billions?: number | null;
  thinking: ThinkingLevel[];
  default_level: string;
  input_per_m: number | null;
  output_per_m: number | null;
  input_long_per_m?: number | null;
  output_long_per_m?: number | null;
  price_change?: { after: string; input_per_m: number; output_per_m: number } | null;
  episode_cost_usd?: number | null;
  movie_cost_usd?: number | null;
  episode_vision_cost_usd?: number | null;
  movie_vision_cost_usd?: number | null;
  supports_media_resolution: boolean;
  /** Pipeline steps this model is offered for */
  tasks: PipelineTask[];
  recommended_for?: PipelineTask[];
  warnings_by_task?: Partial<Record<PipelineTask, string>>;
  suitability_by_task?: Partial<Record<PipelineTask, 'recommended' | 'suitable' | 'warning' | 'unsuitable'>>;
  supports_flex?: boolean;
  /** Share of the Standard price billed on Flex (0.5), or null when Flex isn't offered */
  flex_price_factor?: number | null;
  rank?: number;
  note?: string;
}

export type PipelineTask = 'translation' | 'glossary' | 'vision';

export interface ModelCheckResult {
  ok: boolean;
  error: string | null;
}

export interface ModelCheckResponse {
  /** Keyed by model id */
  results: Record<string, ModelCheckResult>;
  /** Keyed by pipeline step (the vision probe also sends an image) */
  steps?: Partial<Record<PipelineTask, ModelCheckResult & { model: string }>>;
}

export interface SettingsResponse {
  settings: AppSettings;
  catalog: CatalogModel[];
  providers?: Record<string, ProviderSummary>;
  keys?: ProviderKeyRecord[];
  pricing_source: string;
  pricing_checked: string;
}

export interface ProviderKeysResponse {
  keys: ProviderKeyRecord[];
  providers: Record<string, ProviderSummary>;
}

export interface ProviderKeyMutationResponse {
  key?: ProviderKeyRecord;
  deleted?: boolean;
  keys: ProviderKeyRecord[];
  providers: Record<string, ProviderSummary>;
  catalog: CatalogModel[];
  settings: AppSettings;
  discovery_error?: string | null;
}

export interface RefreshProvidersResponse {
  settings: AppSettings;
  catalog: CatalogModel[];
  providers: Record<string, ProviderSummary>;
  keys: ProviderKeyRecord[];
  errors: Record<string, string>;
  discovered_counts: Record<string, number>;
}

export interface OllamaLocalModelInfo {
  name: string;
  size_gb?: number | null;
  param_billions?: number | null;
  quantization?: string | null;
  estimated_vram_gb?: number | null;
  fit: 'optimal' | 'tight' | 'heavy' | 'cpu';
  recommended: boolean;
}

export interface OllamaStatus {
  installed: boolean;
  running: boolean;
  models: string[];
  model_details?: OllamaLocalModelInfo[];
  auto_model?: string | null;
  selected_model: string | null;
  recommended_model: string;
  gpu_name?: string | null;
  vram_total_mb?: number | null;
  vram_total_gb?: number | null;
  cuda_available?: boolean;
  download_url: string;
  installing: boolean;
  step: string | null;
  error: string | null;
}

export type GeminiStage = 'glossary' | 'translation' | 'onscreen' | 'foreign';

export interface StageEstimate {
  model: string;
  thinking: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  thinking_tokens: number;
  cost_usd: number | null;
  flex?: boolean;
  frames?: number;
}

export interface CostEstimate {
  duration_seconds: number;
  segments: number;
  stages: Partial<Record<GeminiStage, StageEstimate>>;
  total_cost_usd: number | null;
}

export interface StageUsage {
  model: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  thinking_tokens: number;
  cost_usd: number | null;
  flex_requests?: number;
  flex_fallbacks?: number;
  standard_requests?: number;
}

export interface ModelUsage extends StageUsage {
  total_tokens: number;
}

export interface LocalUsage {
  model: string;
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens?: number;
  segments_tagged: number;
  frames_filtered: number;
  saved_tokens: number;
  saved_cost_usd: number;
}

export interface JobUsage {
  stages: Partial<Record<GeminiStage | 'sync', StageUsage>>;
  models?: Record<string, ModelUsage>;
  local?: LocalUsage | null;
  total_input_tokens?: number;
  total_output_tokens?: number;
  total_thinking_tokens?: number;
  total_tokens?: number;
  total_cost_usd: number | null;
}

/** POST /api/jobs/{id}/export/save-next-to-video */
export type EmbedMode = 'soft' | 'burn';
export type EmbedFontSize = 'small' | 'medium' | 'large';
export type EmbedQuality = 'standard' | 'high';
export type SubtitleHighlightMode = 'none' | 'word' | 'karaoke';

export type SubtitleFontFamily =
  | 'Heebo'
  | 'Rubik'
  | 'Assistant'
  | 'Secular One'
  | 'Alef'
  | 'Varela Round'
  | 'Frank Ruhl Libre'
  | 'Inter'
  | 'Arial'
  | 'Courier New';

export interface SubtitleStyleSettings {
  fontFamily: SubtitleFontFamily;
  /** Font size in pixels for the video player preview (clamped 12..36, default 18) */
  fontSizePx: number;
  /** Primary text color (#RRGGBB, default #FCD34D) */
  textColor: string;
  /** Outline stroke color (#RRGGBB, default #000000) */
  outlineColor: string;
  /** Outline stroke width (0..6, default 1.6) */
  outlineWidth: number;
  /** Background box color (#RRGGBB, default #000000) */
  backgroundColor: string;
  /** Background opacity percentage 0..100 (default 75) */
  backgroundOpacity: number;
  /** Bottom margin in reference pixels (8..120, default 16) */
  marginV: number;
  /** Bold font weight */
  bold: boolean;
  /** Active-word highlight mode for creator clips */
  highlightMode: SubtitleHighlightMode;
  /** Active-word / karaoke fill color (#RRGGBB) */
  highlightColor: string;
}

export interface EmbedVideoOptions {
  /** soft: extra subtitle track (no re-encode). burn: drawn on the picture, H.264 MP4 */
  mode: EmbedMode;
  use_translated?: boolean;
  apply_rtl?: boolean;
  set_default?: boolean;
  font_size?: EmbedFontSize;
  font_family?: string;
  font_size_px?: number;
  text_color?: string;
  outline_color?: string;
  outline_width?: number;
  background_color?: string;
  background_opacity?: number;
  margin_v?: number;
  bold?: boolean;
  color_speakers?: boolean;
  highlight_mode?: SubtitleHighlightMode;
  highlight_color?: string;
  bilingual?: boolean;
  quality?: EmbedQuality;
  overwrite?: boolean;
}

export interface EmbedVideoStatus {
  task_id: string | null;
  /** exists: nothing started, the output file is already there (send overwrite to replace it) */
  state: 'running' | 'done' | 'error' | 'cancelled' | 'exists';
  mode: EmbedMode;
  percent: number;
  /** Full path next to the video, or just the file name for an uploaded video's copy */
  path: string;
  file_name: string;
  next_to_video: boolean;
  /** Set when an uploaded video's copy is ready to download */
  download_url: string | null;
  error: string | null;
  /** copy | h264_nvenc | libx264 */
  encoder: string | null;
}

export interface SaveNextToVideoResult {
  saved: boolean;
  path: string;
  /** The file already existed; with overwrite=false nothing was written */
  exists: boolean;
}

export type HistoryAction =
  | 'original'
  | 'edit'
  | 'edit_timing'
  | 'bulk_edit'
  | 'insert'
  | 'delete'
  | 'delete_many'
  | 'split'
  | 'merge'
  | 'shift_time'
  | 'move'
  | 'retime'
  | 'translate'
  | 'diarize'
  | 'rerun_stage'
  | 'external';

/** One step of a project's edit history (the subtitles as they were after it) */
export interface HistoryEntry {
  id: number;
  action: HistoryAction | string;
  details: {
    index?: number;
    count?: number;
    from?: number;
    to?: number;
    scope?: string;
    stage?: string;
    start_time?: number;
    end_time?: number;
    fields?: string[];
  };
  created_at: string;
  segment_count: number;
}

/** GET /api/jobs/{id}/history — oldest first; `cursor` is the step the subtitles are at now */
export interface EditHistory {
  cursor: number | null;
  can_undo: boolean;
  can_redo: boolean;
  entries: HistoryEntry[];
}

export interface HistoryRestoreResult {
  segments: SubtitleSegment[];
  history: EditHistory;
}

export interface WaveformData {
  job_id: string;
  peaks_per_second: number;
  duration: number;
  peaks: number[];
}

export interface DatabaseBackup {
  name: string;
  bytes: number;
  created_at: string;
}

export interface BackupsState {
  backups: DatabaseBackup[];
  /** A backup chosen to be restored on the next start */
  pending_restore: string | null;
  keep: number;
}
