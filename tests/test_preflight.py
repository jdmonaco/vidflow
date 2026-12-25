"""Preflight policy: what stops a run, what only warns, what never blocks."""

import json

import aikit
import pytest

from vidflow.cli import main
from vidflow.preflight import preflight

SIBLING = "accounts/fireworks/models/glm-5p3-flash"


def stub_check(monkeypatch, status, **kwargs):
    """Replace aikit.check_model; returns the list of recorded calls."""
    calls = []

    def fake(model, provider=None, **kw):
        calls.append((model, provider, kw))
        info = aikit.ModelInfo(model, provider, loaded=kwargs.get("loaded"))
        return aikit.ModelCheck(
            status,
            model,
            provider,
            info=info if status == "found" else None,
            missing=kwargs.get("missing", ()),
            suggestions=kwargs.get("suggestions", ()),
        )

    monkeypatch.setattr(aikit, "check_model", fake)
    return calls


@pytest.fixture
def fireworks_key(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "fw-key")


def test_default_model_is_not_looked_up(monkeypatch):
    calls = stub_check(monkeypatch, "not_found")
    assert preflight("transcribe", None, None).error is None
    assert calls == []


def test_local_not_found_is_a_usage_error(monkeypatch):
    stub_check(monkeypatch, "not_found", suggestions=("primary",))
    check = preflight("polish", "primry", None)
    assert check.exit_code == 2
    assert "Did you mean: primary?" in check.error.message


def test_fireworks_not_found_only_warns(monkeypatch, fireworks_key, capsys):
    stub_check(monkeypatch, "not_found")
    assert preflight("polish", "accounts/joe/models/tuned", None).error is None
    assert "trying it anyway" in capsys.readouterr().err


def test_unknown_never_blocks(monkeypatch):
    stub_check(monkeypatch, "unknown")
    assert preflight("transcribe", "anything", None).error is None


def test_text_only_model_is_rejected_for_transcribe(monkeypatch, fireworks_key):
    calls = stub_check(monkeypatch, "found", missing=("vision",), suggestions=(SIBLING,))
    check = preflight("transcribe", "glm-5p3", "fireworks")
    assert check.exit_code == 2
    assert "image input" in check.error.message and SIBLING in check.error.message
    assert calls[0][2]["requires"] == ("chat", "vision", "tools")


def test_polish_needs_only_chat(monkeypatch):
    calls = stub_check(monkeypatch, "found", loaded=True)
    assert preflight("polish", "fast", None).error is None
    assert calls[0][2]["requires"] == ("chat",)


def test_no_tool_support_turns_citations_off(monkeypatch, capsys):
    stub_check(monkeypatch, "found", missing=("tools",), loaded=True)
    check = preflight("transcribe", "ocr", None)
    assert check.error is None and check.citations is False
    assert "citation search is off" in capsys.readouterr().err


def test_unloaded_model_is_announced(monkeypatch, capsys):
    stub_check(monkeypatch, "found", loaded=False)
    preflight("polish", "qwen38-27b", None)
    assert "not loaded" in capsys.readouterr().err


def test_missing_key_blocks_a_run_but_not_a_dry_run(monkeypatch):
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    assert "FIREWORKS_API_KEY" in preflight("polish", None, "fireworks").error.message
    assert preflight("polish", None, "fireworks", dry_run=True).error is None


@pytest.mark.parametrize("command", ["youtube", "local"])
def test_bad_model_stops_before_capture(monkeypatch, tmp_path, capsys, command):
    stub_check(monkeypatch, "not_found")

    def no_capture(**kw):
        pytest.fail("captured despite a bad model")

    monkeypatch.setattr("vidflow.capture.capture_youtube", no_capture)
    monkeypatch.setattr("vidflow.capture.capture_local", no_capture)
    target = "dQw4w9WgXcQ" if command == "youtube" else str(tmp_path / "a.mp4")
    code = main([command, target, "--transcribe", "-m", "nope", "-o", str(tmp_path), "--json"])
    assert code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["success"] is False and "nope" in out["message"]


def test_capture_without_post_processing_skips_the_lookup(monkeypatch, tmp_path):
    calls = stub_check(monkeypatch, "not_found")
    main(["youtube", "dQw4w9WgXcQ", "-m", "nope", "--dry-run", "-o", str(tmp_path)])
    assert calls == []


def test_citations_flag_reaches_transcription(monkeypatch, tmp_path):
    from vidflow.cli_common import OperationResult

    stub_check(monkeypatch, "found", missing=("tools",), loaded=True)
    seen = {}

    def fake_transcribe(**kw):
        seen.update(kw)
        return OperationResult(success=True, message="ok")

    monkeypatch.setattr("vidflow.transcribe.transcribe_markdown", fake_transcribe)
    assert main(["transcribe", str(tmp_path / "a.md"), "-m", "ocr"]) == 0
    assert seen["citations"] is False
