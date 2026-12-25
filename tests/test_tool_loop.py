"""Exa citation tool loop: presence-based branching, budgets, retries.

The loop branches on whether the model returned tool calls, not on
finish_reason, because hosted models are not guaranteed to set "tool_calls".
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vidflow.transcribe.models import TimestampSection
from vidflow.transcribe.processor import VidscribeProcessor
from vidflow.transcribe.prompts import (
    MAX_TOOL_CALLS_PER_BATCH,
    SEARCH_BUDGET_EXHAUSTED,
    SEARCH_FINAL_INSTRUCTION,
    SEARCH_MAX_REPEATS,
    SEARCH_REPEAT_PREFIX,
)


@pytest.fixture
def no_warm(monkeypatch):
    monkeypatch.setattr("vidflow.transcribe.processor.aikit.warm", lambda *a, **k: None)


def _section(ts: str) -> TimestampSection:
    return TimestampSection(
        timestamp=ts,
        image_embed=f"![[img/{ts}.jpg]]",
        image_path=MagicMock(exists=lambda: False),
        existing_text="raw caption text",
    )


# --- Search dedup and budget exhaustion -------------------------------------


def _search_processor(no_warm) -> VidscribeProcessor:
    processor = VidscribeProcessor(
        api_key=None, model="primary", json_output=True, exa_api_key="fake-exa"
    )
    processor._execute_exa_search = MagicMock(side_effect=lambda q: f"result for {q}")
    return processor


def test_reworded_citation_queries_are_not_searched_again(no_warm):
    processor = _search_processor(no_warm)
    processor._batch_queries = []

    first = processor._search_with_dedup(
        "Malhotra Bowers 2024 background perturbations IT object recognition"
    )
    reworded = processor._search_with_dedup(
        "Malhotra Bowers 2024 deep neural network models human vision background"
    )
    quoted = processor._search_with_dedup('Malhotra Bowers 2024 "background" "IT" "object"')
    other = processor._search_with_dedup("Tanaka 2019 retinal OSR circuit prediction")

    assert first == "result for Malhotra Bowers 2024 background perturbations IT object recognition"
    assert reworded.startswith(SEARCH_REPEAT_PREFIX.split("{")[0]) and first in reworded
    assert quoted.startswith(SEARCH_REPEAT_PREFIX.split("{")[0])
    assert other == "result for Tanaka 2019 retinal OSR circuit prediction"
    assert processor._execute_exa_search.call_count == 2


def test_different_author_year_is_not_a_repeat_despite_topic_overlap(no_warm):
    processor = _search_processor(no_warm)
    processor._batch_queries = []
    processor._search_with_dedup(
        "Feather et al. 2019 auditory cortex hierarchical network natural sound"
    )
    other = processor._search_with_dedup(
        "Yamins et al. 2018 auditory cortex hierarchical network natural sound"
    )
    assert other.startswith("result for Yamins")
    assert processor._execute_exa_search.call_count == 2


def test_et_al_does_not_hide_the_citation_key(no_warm):
    processor = _search_processor(no_warm)
    processor._batch_queries = []
    processor._search_with_dedup("Schrimpf Kubilius 2018 neural predictivity ImageNet")
    repeat = processor._search_with_dedup("Schrimpf Kubilius et al. 2018 brain score")
    assert repeat.startswith(SEARCH_REPEAT_PREFIX.split("{")[0])
    assert processor._execute_exa_search.call_count == 1


def test_overlap_without_year_is_also_a_repeat(no_warm):
    processor = _search_processor(no_warm)
    processor._batch_queries = []
    processor._search_with_dedup("hardware lottery Hooker Communications ACM")
    repeat = processor._search_with_dedup("Hooker hardware lottery Communications of the ACM")
    assert repeat.startswith(SEARCH_REPEAT_PREFIX.split("{")[0])
    assert processor._execute_exa_search.call_count == 1


# --- Tool loop --------------------------------------------------------------


def test_local_lane_forces_final_turn_at_budget(no_warm, monkeypatch, tmp_path):
    processor = VidscribeProcessor(
        api_key=None, model="primary", json_output=True, exa_api_key="fake-exa"
    )
    processor._execute_exa_search = MagicMock(side_effect=lambda q: f"result for {q}")
    sections = [_section("00:00:00")]
    final_text = "## 00:00:00\n![[img/00:00:00.jpg]]\nSlide.\n\nText."
    seen = []
    n = [0]

    def fake_stream_text(client, model, messages, **kw):
        seen.append(list(messages))
        if messages[-1] == {"role": "user", "content": SEARCH_FINAL_INSTRUCTION}:
            return SimpleNamespace(text=final_text, finish_reason="stop", tool_calls=[])
        n[0] += 1
        call = {
            "id": f"tc_{n[0]}",
            "type": "function",
            "function": {
                "name": "exa_search",
                "arguments": json.dumps({"query": f"Ref{n[0]} 20{n[0]:02d} topic"}),
            },
        }
        return SimpleNamespace(text="", finish_reason="tool_calls", tool_calls=[call])

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    contents = processor.process_markdown_batch(sections, [], tmp_path, MagicMock(), 1, 1)

    assert contents == ["Slide.\n\nText."]
    assert processor._execute_exa_search.call_count == MAX_TOOL_CALLS_PER_BATCH
    # The over-budget call was answered with the exhausted notice before the final instruction
    tool_msgs = [m for m in seen[-1] if m.get("role") == "tool"]
    assert tool_msgs[-1]["content"] == SEARCH_BUDGET_EXHAUSTED


def test_repeated_searches_exhaust_the_budget_early(no_warm, monkeypatch, tmp_path):
    """A model that ignores the repeat notice gets cut off after a few repeats."""
    processor = VidscribeProcessor(
        api_key=None, model="primary", json_output=True, exa_api_key="fake-exa"
    )
    processor._execute_exa_search = MagicMock(return_value="result")
    sections = [_section("00:00:00")]
    final_text = "## 00:00:00\n![[img/00:00:00.jpg]]\nSlide.\n\nText."
    turns = [0]

    def fake_stream_text(client, model, messages, **kw):
        turns[0] += 1
        if messages[-1] == {"role": "user", "content": SEARCH_FINAL_INSTRUCTION}:
            return SimpleNamespace(text=final_text, finish_reason="stop", tool_calls=[])
        call = {
            "id": f"tc_{turns[0]}",
            "type": "function",
            "function": {
                "name": "exa_search",
                "arguments": json.dumps({"query": "Li 2023 Othello-GPT"}),
            },
        }
        return SimpleNamespace(text="", finish_reason="tool_calls", tool_calls=[call])

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    contents = processor.process_markdown_batch(sections, [], tmp_path, MagicMock(), 1, 1)

    assert contents == ["Slide.\n\nText."]
    assert processor._execute_exa_search.call_count == 1
    # 1 real search + SEARCH_MAX_REPEATS repeats + 1 exhausted turn + 1 final turn
    assert turns[0] == SEARCH_MAX_REPEATS + 3


def _search_call(i: int) -> dict:
    return {
        "id": f"tc_{i}",
        "type": "function",
        "function": {"name": "exa_search", "arguments": json.dumps({"query": "Li 2023 Othello"})},
    }


def test_local_lane_final_turn_offers_no_tools(no_warm, monkeypatch, tmp_path):
    """With the tool still offered, the forced final turn intermittently returned no template."""
    processor = VidscribeProcessor(
        api_key=None, model="primary", json_output=True, exa_api_key="fake-exa"
    )
    processor._execute_exa_search = MagicMock(return_value="result")
    final_text = "## 00:00:00\n![[img/00:00:00.jpg]]\nSlide."
    offered = []

    def fake_stream_text(client, model, messages, tools=None, **kw):
        offered.append(bool(tools))
        if messages[-1] == {"role": "user", "content": SEARCH_FINAL_INSTRUCTION}:
            return SimpleNamespace(text=final_text, finish_reason="stop", tool_calls=[])
        return SimpleNamespace(
            text="", finish_reason="tool_calls", tool_calls=[_search_call(len(offered))]
        )

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    contents = processor.process_markdown_batch(
        [_section("00:00:00")], [], tmp_path, MagicMock(), 1, 1
    )

    assert contents == ["Slide."]
    assert offered[-1] is False
    assert all(offered[:-1])


def test_templateless_response_retried_without_search(no_warm, monkeypatch, tmp_path):
    processor = VidscribeProcessor(
        api_key=None, model="primary", json_output=True, exa_api_key="fake-exa"
    )
    final_text = "## 00:00:00\n![[img/00:00:00.jpg]]\nSlide."
    calls = []

    def fake_stream_text(client, model, messages, tools=None, **kw):
        calls.append(bool(tools))
        text = "I have finished the searches." if len(calls) == 1 else final_text
        return SimpleNamespace(text=text, finish_reason="stop", tool_calls=[])

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    contents = processor.process_markdown_batch(
        [_section("00:00:00")], [], tmp_path, MagicMock(), 1, 1
    )

    assert contents == ["Slide."]
    assert calls == [True, False]  # retry ran with citation search off
    assert processor.exa_enabled is True  # and restored afterwards


def test_response_with_sections_not_retried(no_warm, monkeypatch, tmp_path):
    processor = VidscribeProcessor(api_key=None, model="primary", json_output=True)
    calls = []

    def fake_stream_text(client, model, messages, **kw):
        calls.append(1)
        return SimpleNamespace(text="## 00:00:00\n\n", finish_reason="stop", tool_calls=[])

    monkeypatch.setattr("vidflow.transcribe.processor.aikit.stream_text", fake_stream_text)
    processor.process_markdown_batch([_section("00:00:00")], [], tmp_path, MagicMock(), 1, 1)
    assert len(calls) == 1
