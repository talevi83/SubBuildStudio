import type { JobConfig } from '../types';

/** The Setup screen's current settings, as a watch folder keeps them (never the API key). */
export function folderConfigFrom(config: JobConfig, saveNextToVideo: boolean): Partial<JobConfig> {
  const { gemini_api_key_override: _key, selected_subtitle_stream: _stream, ...rest } = config;
  void _key;
  void _stream;
  return { ...rest, auto_save_srt: saveNextToVideo };
}
