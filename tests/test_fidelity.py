"""Caption fidelity: responses that parse but lose or shift the speech."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vidflow.transcribe import polish_markdown
from vidflow.transcribe.fidelity import caption_recall, damaged_sections
from vidflow.transcribe.models import TimestampSection
from vidflow.transcribe.processor import VidscribeProcessor

STAMPS = ("00:00:00", "00:00:15", "00:00:30")
CAPTIONS = (
    "the cortex builds uh layered maps of visual space from retinal input during early development",
    "grid cells fire in triangular lattices whenever animals explore open arenas under steady lighting",
    "sharp wave ripples replay recent trajectories while rodents rest quietly between maze running trials",
)


def _response(texts) -> str:
    return "\n\n".join(
        f"## {ts}\n![[images/{i}.jpg]]\n\n> A slide.\n\n{text}"
        for i, (ts, text) in enumerate(zip(STAMPS, texts))
    )


GOOD = _response([c.replace(" uh", "").capitalize() + "." for c in CAPTIONS])
DROPPED = _response(["", "", ""])
SHIFTED = _response([CAPTIONS[1], CAPTIONS[2], ""])
ONE_LOST = _response([CAPTIONS[0], "", CAPTIONS[2]])


@pytest.fixture
def replies(monkeypatch):
    """Queue model replies; returns (queue, list of requests made)."""
    monkeypatch.setattr("vidflow.transcribe.processor.aikit.warm", lambda *a, **k: None)
    queue, calls = [], []

    def fake_stream_text(client, model, messages, **kw):
        calls.append(messages)
        return SimpleNamespace(text=queue.pop(0), finish_reason="stop", tool_calls=[])

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    return queue, calls


def _run(tmp_path, text_only=False):
    processor = VidscribeProcessor(None, "primary", json_output=True, text_only=text_only)
    sections = [
        TimestampSection(ts, f"![[images/{i}.jpg]]", Path("/none.jpg"), existing_text=caption)
        for i, (ts, caption) in enumerate(zip(STAMPS, CAPTIONS))
    ]
    contents = processor.process_markdown_batch(sections, [], tmp_path, MagicMock(), 1, 1)
    return processor, contents


def test_recall_ignores_descriptions_and_short_captions():
    assert caption_recall(CAPTIONS[0], f"> {CAPTIONS[0]}") == 0.0
    assert caption_recall(CAPTIONS[0], CAPTIONS[0].upper()) == 1.0
    assert caption_recall("too short to judge", "") is None
    assert caption_recall("", "") is None


def test_captionless_sections_are_never_damaged():
    section = TimestampSection(STAMPS[0], "![[a.jpg]]", Path("/none.jpg"))
    assert damaged_sections([section], [""]) == []


def test_sound_response_is_not_retried(replies, tmp_path):
    queue, calls = replies
    queue.append(GOOD)
    processor, _ = _run(tmp_path)
    assert len(calls) == 1 and processor.damaged_timestamps == []


@pytest.mark.parametrize("bad", [DROPPED, SHIFTED])
def test_damaged_response_is_retried(replies, tmp_path, bad):
    queue, calls = replies
    queue.extend([bad, GOOD])
    processor, contents = _run(tmp_path)
    assert len(calls) == 2 and processor.damaged_timestamps == []
    assert "layered maps" in contents[0]


def test_better_response_wins_and_the_rest_is_reported(replies, tmp_path):
    queue, calls = replies
    queue.extend([ONE_LOST, DROPPED])
    processor, contents = _run(tmp_path)
    assert len(calls) == 2
    assert processor.damaged_timestamps == ["00:00:15"]
    assert "layered maps" in contents[0]


def test_templateless_batch_gets_only_one_retry(replies, tmp_path):
    queue, calls = replies
    queue.extend(["I have finished.", DROPPED])
    processor, _ = _run(tmp_path)
    assert len(calls) == 2 and processor.damaged_timestamps == list(STAMPS)


def test_polish_keeps_original_captions_when_still_damaged(replies, tmp_path):
    queue, _ = replies
    queue.extend([ONE_LOST, ONE_LOST])
    note = tmp_path / "note.md"
    body = "\n\n".join(
        f"## {ts}\n![[images/{i}.jpg]]\n\n{c}" for i, (ts, c) in enumerate(zip(STAMPS, CAPTIONS))
    )
    note.write_text(f"---\ntitle: T\n---\n\n# T\n\n{body}\n", encoding="utf-8")
    result = polish_markdown(note, json_output=True)
    assert result.success
    assert result.data["damaged_sections"] == ["00:00:15"]
    assert "original captions kept" in result.message
    assert CAPTIONS[1] in note.read_text(encoding="utf-8")
    json.loads(result.to_json())
