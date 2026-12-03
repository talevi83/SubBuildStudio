import types
import pytest

from app.pipeline.gap_recovery import is_hallucinated_loop, is_prompt_echo
from app.providers.transcription import faster_whisper as fw


def test_derive_title_prompt_strips_episode_codes_but_keeps_years():
    assert fw.derive_title_prompt("S01E06.Basketball.Blues.1080p.WEB-DL.mkv") == "Basketball Blues"
    assert fw.derive_title_prompt("Show.Name.1x06.Final.Shot.720p.mkv") == "Show Name Final Shot"
    assert fw.derive_title_prompt("The.Uprising.2026.1080p.WEB-DL.x265.mkv") == "The Uprising (2026)"


def test_is_prompt_echo_catches_echoes_and_preserves_dialogue():
    assert is_prompt_echo(
        "S01E06 Basketball Blues S01E06 Basketball Blues S01E06 Basketball Blues",
        "Basketball Blues",
        exact_match=True,
    ) is True
    assert is_prompt_echo(
        "Basketball Blues Basketball Blues",
        "Basketball Blues",
        exact_match=False,
    ) is True
    assert is_prompt_echo("Basketball Blues", "Basketball Blues", exact_match=True) is True
    assert is_prompt_echo("Basketball Blues", "Basketball Blues", exact_match=False) is False
    assert is_prompt_echo(
        "I love playing basketball on Sundays.",
        "Basketball Blues",
        exact_match=True,
    ) is False


def test_is_hallucinated_loop_catches_phrase_loops_and_preserves_natural_speech():
    assert is_hallucinated_loop("S01E06 Basketball Blues S01E06 Basketball Blues S01E06 Basketball Blues") is True
    assert is_hallucinated_loop("wait wait wait wait wait wait wait wait") is True
    assert is_hallucinated_loop("Go, go, go!") is False
    assert is_hallucinated_loop("Wait a second, wait a second.") is False
    assert is_hallucinated_loop("I'm sorry, I'm sorry, I'm so sorry.") is False


@pytest.mark.asyncio
async def test_faster_whisper_main_pass_filters_prompt_echoes_and_loops(monkeypatch):
    def _seg(start, end, text):
        return types.SimpleNamespace(
            start=start,
            end=end,
            text=text,
            avg_logprob=-0.25,
            words=[types.SimpleNamespace(word=w, start=start, end=end, probability=0.9) for w in text.split()],
        )

    class _FakeModel:
        def transcribe(self, audio_path, **kwargs):
            segs = [
                _seg(1.0, 2.5, "Basketball Blues"),
                _seg(67.38, 80.84, "S01E06 Basketball Blues S01E06 Basketball Blues S01E06 Basketball Blues"),
                _seg(82.0, 84.5, "Hey, pass the ball to me!"),
            ]
            info = types.SimpleNamespace(duration=120.0, language="en")
            return iter(segs), info

    tr = fw.FasterWhisperTranscriber(
        model_size_or_path="tiny",
        device="cpu",
        compute_type="int8",
        file_name="S01E06.Basketball.Blues.1080p.WEB-DL.mkv",
    )
    monkeypatch.setattr(tr, "_get_model", lambda: _FakeModel())

    result = await tr.transcribe("dummy.wav", language="en")
    assert [s.text for s in result] == ["Hey, pass the ball to me!"]
