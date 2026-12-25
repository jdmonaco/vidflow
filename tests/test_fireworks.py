"""Fireworks lane: OpenAI-compatible client, request shape, limits, frontmatter."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vidflow.models_config import MODEL_FIREWORKS
from vidflow.transcribe import resolve_api_key
from vidflow.transcribe.models import TimestampSection
from vidflow.transcribe.processor import VidscribeProcessor
from vidflow.transcribe.prompts import (
    FIREWORKS_BATCH_MAX_TOKENS,
    FIREWORKS_MAX_IMAGES_PER_REQUEST,
    FIREWORKS_MAX_REQUEST_SIZE_BYTES,
    TEMPLATE_FILL_PROMPT,
)

VALID_YAML = (
    "title: Fireworks Generated Title\n"
    "created: 2026-12-19\n"
    "tags:\n  - test\n"
    "description: A test transcript.\n"
)

FINAL_TEXT = "## 00:00:00\n![[img/00:00:00.jpg]]\nSlide.\n\nText."


@pytest.fixture
def fireworks_spy(monkeypatch):
    """Capture the client built by aikit.fireworks_client without network."""
    sentinel = MagicMock(name="fireworks-client")
    calls = {}

    def fake_client(api_key=None, **kwargs):
        calls["api_key"] = api_key
        return sentinel

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.fireworks_client", fake_client)
    return sentinel, calls


def _section(ts: str, exists: bool = True) -> TimestampSection:
    image_path = MagicMock()
    image_path.exists.return_value = exists
    image_path.suffix = ".jpg"
    return TimestampSection(
        timestamp=ts,
        image_embed=f"![[img/{ts}.jpg]]",
        image_path=image_path,
        existing_text="raw caption text",
    )


def _processor(
    fireworks_spy,
    *,
    text_only: bool = True,
    background_context: str = "",
    exa_api_key: str | None = None,
) -> VidscribeProcessor:
    return VidscribeProcessor(
        api_key="fw-key",
        model=MODEL_FIREWORKS,
        json_output=True,
        text_only=text_only,
        background_context=background_context,
        exa_api_key=exa_api_key,
    )


class TestFireworksLaneSetup:
    def test_uses_fireworks_client_and_limits(self, fireworks_spy):
        sentinel, calls = fireworks_spy
        processor = _processor(fireworks_spy)

        assert processor.provider == "fireworks"
        assert processor.client is sentinel
        assert calls["api_key"] == "fw-key"
        assert processor._max_request_bytes == FIREWORKS_MAX_REQUEST_SIZE_BYTES
        assert processor._max_images == FIREWORKS_MAX_IMAGES_PER_REQUEST
        assert processor._batch_max_tokens == FIREWORKS_BATCH_MAX_TOKENS

    def test_does_not_warm_local_gateway(self, fireworks_spy, monkeypatch):
        def fail_warm(*args, **kwargs):
            raise AssertionError("fireworks lane must not warm the local gateway")

        monkeypatch.setattr("vidflow.transcribe.processor.aikit.warm", fail_warm)
        _processor(fireworks_spy)

    def test_bare_id_resolves_key_via_provider(self, monkeypatch):
        monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")
        key, error = resolve_api_key("deepseek-v4p1-flash-1214", "fireworks")
        assert key == "fw-key"
        assert error is None

    def test_processor_rejects_anthropic_model(self):
        with pytest.raises(ValueError, match="no longer supported"):
            VidscribeProcessor(
                api_key=None, model="claude-opus-5", json_output=True, text_only=True
            )


class TestFireworksRequestShape:
    def _run_request(self, fireworks_spy, monkeypatch, tmp_path, *, background_context=""):
        sentinel, _ = fireworks_spy
        processor = _processor(
            fireworks_spy, text_only=False, background_context=background_context
        )
        monkeypatch.setattr("vidflow.transcribe.processor.find_magick_command", lambda: "magick")
        processor.prepare_image = lambda path, temp_dir, index: Path("/tmp/frame.jpg")
        processor.image_to_base64 = lambda path: "QUJD"
        captured = {}

        def fake_stream_text(client, model, messages, **kwargs):
            captured.update(client=client, model=model, messages=messages, kwargs=kwargs)
            return SimpleNamespace(text=FINAL_TEXT, finish_reason="stop", tool_calls=[])

        monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
        sections = [_section("00:00:00")]
        processor._request_batch(sections, [], tmp_path, MagicMock(), 1, 1)
        return processor, captured

    def test_images_are_openai_parts_without_cache_control(
        self, fireworks_spy, monkeypatch, tmp_path
    ):
        sentinel, _ = fireworks_spy
        processor, captured = self._run_request(
            fireworks_spy, monkeypatch, tmp_path, background_context="context"
        )
        content = captured["messages"][0]["content"]
        image_blocks = [b for b in content if b.get("type") == "image_url"]
        assert len(image_blocks) == 1
        assert image_blocks[0]["image_url"]["url"] == "data:image/jpeg;base64,QUJD"
        assert all("cache_control" not in block for block in content)

        assert captured["client"] is sentinel
        assert captured["model"] == MODEL_FIREWORKS
        assert captured["kwargs"]["cloud"] is True
        assert captured["kwargs"]["max_tokens"] == FIREWORKS_BATCH_MAX_TOKENS
        assert captured["kwargs"]["temperature"] == processor.temperature

    def test_request_size_cap_truncates_images(self, fireworks_spy, monkeypatch, tmp_path):
        processor = _processor(fireworks_spy, text_only=False)
        monkeypatch.setattr("vidflow.transcribe.processor.find_magick_command", lambda: "magick")
        processor.prepare_image = lambda path, temp_dir, index: Path("/tmp/frame.jpg")
        processor.image_to_base64 = lambda path: "A" * 100
        # Room for the prompt plus one 100-byte image, not two
        processor._max_request_bytes = len(TEMPLATE_FILL_PROMPT) + 150
        captured = {}

        def fake_stream_text(client, model, messages, **kwargs):
            captured["messages"] = messages
            return SimpleNamespace(text=FINAL_TEXT, finish_reason="stop", tool_calls=[])

        monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
        sections = [_section("00:00:00"), _section("00:00:01")]
        processor._request_batch(sections, [], tmp_path, MagicMock(), 1, 1)

        content = captured["messages"][0]["content"]
        assert len([b for b in content if b.get("type") == "image_url"]) == 1


class TestFireworksFrontmatter:
    def test_calls_fireworks_directly(self, fireworks_spy):
        sentinel, _ = fireworks_spy
        response = MagicMock()
        response.choices[0].message.content = VALID_YAML
        sentinel.chat.completions.create.return_value = response
        processor = _processor(fireworks_spy)

        frontmatter = processor.generate_frontmatter("some transcript")

        call_kwargs = sentinel.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == MODEL_FIREWORKS
        assert call_kwargs["max_tokens"] == 4000
        assert "temperature" not in call_kwargs
        assert frontmatter["title"] == "Fireworks Generated Title"


class TestFireworksToolLoop:
    def test_tool_calls_dispatch_through_openai_loop(self, fireworks_spy, monkeypatch, tmp_path):
        sentinel, _ = fireworks_spy
        monkeypatch.setattr("vidflow.transcribe.processor.find_magick_command", lambda: "magick")
        # Citation search is a vision-mode feature (disabled under text_only)
        processor = _processor(fireworks_spy, text_only=False, exa_api_key="fake-exa")
        processor._execute_exa_search = MagicMock(return_value="search results")
        seen = []
        n = [0]

        def fake_stream_text(client, model, messages, **kwargs):
            seen.append({"client": client, "kwargs": kwargs, "messages": list(messages)})
            if n[0] >= 1:
                return SimpleNamespace(text=FINAL_TEXT, finish_reason="stop", tool_calls=[])
            n[0] += 1
            call = {
                "id": f"tc_{n[0]}",
                "type": "function",
                "function": {
                    "name": "exa_search",
                    "arguments": json.dumps({"query": "Ref1 2024 topic"}),
                },
            }
            # finish_reason "stop" with tool calls: the loop must branch on the
            # presence of tool calls, not on finish_reason.
            return SimpleNamespace(text="", finish_reason="stop", tool_calls=[call])

        monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
        contents = processor.process_markdown_batch(
            [_section("00:00:00", exists=False)], [], tmp_path, MagicMock(), 1, 1
        )

        assert contents == ["Slide.\n\nText."]
        assert processor._execute_exa_search.call_count == 1
        assert seen[0]["client"] is sentinel
        assert seen[0]["kwargs"]["cloud"] is True
