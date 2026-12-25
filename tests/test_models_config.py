"""Tests for model defaults, provider inference, and model-id resolution."""

import aikit
import pytest

from vidflow.models_config import (
    DEFAULT_MODEL,
    LOCAL_QUICK,
    MODEL_FIREWORKS,
    PROVIDER_CHOICES,
    resolve_model,
)


def test_default_is_local_primary():
    # Local inference is the default lane; Fireworks ids are the cloud lane.
    assert DEFAULT_MODEL == "primary"
    assert LOCAL_QUICK == "quick"


def test_provider_inference():
    assert aikit.provider_for(DEFAULT_MODEL) == "local"
    assert aikit.provider_for(MODEL_FIREWORKS) == "fireworks"
    # Any path-style id is Fireworks (other accounts' fine-tunes included)
    assert aikit.provider_for("accounts/joe/models/my-finetune") == "fireworks"
    # A bare Fireworks catalog name needs --provider fireworks
    assert aikit.provider_for("deepseek-v4p1-flash-1214") == "local"
    # aikit still knows the Anthropic provider for other tools
    assert aikit.provider_for("claude-opus-5") == "anthropic"


def test_provider_choices_are_local_and_fireworks():
    assert PROVIDER_CHOICES == ("local", "fireworks")
    for choice in PROVIDER_CHOICES:
        assert aikit.provider_for("primary", choice) == choice


def test_resolve_model_expands_bare_fireworks_name():
    model, provider = resolve_model("deepseek-v4p1-flash-1214", "fireworks")
    assert model == MODEL_FIREWORKS
    assert provider == "fireworks"

    # Full path passes through; local ids are untouched
    assert resolve_model(MODEL_FIREWORKS) == (MODEL_FIREWORKS, "fireworks")
    assert resolve_model("primary") == ("primary", "local")


def test_provider_dependent_default_model():
    assert resolve_model() == ("primary", "local")
    assert resolve_model(None, "local") == ("primary", "local")
    assert resolve_model(None, "fireworks") == (MODEL_FIREWORKS, "fireworks")
    with pytest.raises(ValueError, match="no longer supported"):
        resolve_model(None, "anthropic")
    with pytest.raises(ValueError, match="unknown provider"):
        resolve_model(None, "azure")


def test_anthropic_models_are_rejected():
    with pytest.raises(ValueError, match="no longer supported"):
        resolve_model("claude-opus-5")
    with pytest.raises(ValueError, match="vidflow-0.10-with-anthropic"):
        resolve_model("primary", "anthropic")
