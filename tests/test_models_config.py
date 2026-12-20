"""Tests for model defaults, provider inference, and sampling compatibility."""

import aikit

from vidflow.models_config import (
    DEFAULT_MODEL,
    LOCAL_QUICK,
    MODEL_FIREWORKS,
    MODEL_HAIKU,
    MODEL_OPUS,
    MODEL_SONNET,
    PROVIDER_CHOICES,
    model_accepts_temperature,
    resolve_model,
)


def test_default_is_local_primary():
    # Local inference is the default lane; cloud ids are the escape hatch.
    assert DEFAULT_MODEL == "primary"
    assert LOCAL_QUICK == "quick"


def test_provider_inference():
    assert aikit.provider_for(DEFAULT_MODEL) == "local"
    assert aikit.provider_for(MODEL_OPUS) == "anthropic"
    assert aikit.provider_for(MODEL_FIREWORKS) == "fireworks"
    # Any path-style id is Fireworks (other accounts' fine-tunes included)
    assert aikit.provider_for("accounts/joe/models/my-finetune") == "fireworks"
    # A bare Fireworks catalog name needs --provider fireworks
    assert aikit.provider_for("deepseek-v4p1-flash-1214") == "local"


def test_provider_choices_include_fireworks():
    assert PROVIDER_CHOICES == ("local", "fireworks", "anthropic")
    for choice in PROVIDER_CHOICES:
        assert aikit.provider_for("primary", choice) == choice


def test_resolve_model_expands_bare_fireworks_name():
    model, provider = resolve_model("deepseek-v4p1-flash-1214", "fireworks")
    assert model == MODEL_FIREWORKS
    assert provider == "fireworks"

    # Full path passes through; local and Anthropic ids are untouched
    assert resolve_model(MODEL_FIREWORKS) == (MODEL_FIREWORKS, "fireworks")
    assert resolve_model("primary") == ("primary", "local")
    assert resolve_model(MODEL_OPUS) == (MODEL_OPUS, "anthropic")


def test_fireworks_models_accept_temperature():
    assert model_accepts_temperature(MODEL_FIREWORKS)


def test_escape_hatch_models_are_current():
    assert MODEL_OPUS == "claude-opus-5"
    assert MODEL_SONNET == "claude-sonnet-5"
    assert MODEL_HAIKU == "claude-haiku-4-5"


def test_five_family_rejects_temperature():
    for model in (
        MODEL_OPUS,
        MODEL_SONNET,
        "claude-opus-5-5",
        "claude-fable-5",
        "claude-fable-5-1",
        "claude-mythos-5-1",
        "claude-opus-4-8",
        "claude-opus-4-7",
    ):
        assert not model_accepts_temperature(model), model


def test_pre_47_models_accept_temperature():
    for model in (
        MODEL_HAIKU,
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-opus-4-5-20251101",
        "claude-sonnet-4-20250514",
        "claude-opus-4-1-20250805",
        "claude-3-5-sonnet-20241022",
        "claude-3-7-sonnet-latest",
    ):
        assert model_accepts_temperature(model), model


def test_local_slots_accept_temperature():
    assert model_accepts_temperature(DEFAULT_MODEL)
    assert model_accepts_temperature(LOCAL_QUICK)


def test_unknown_anthropic_model_omits_temperature():
    # Safe default: omitting sampling params is always valid; sending them to
    # a newer model is not. A claude-* id we cannot parse gets no temperature.
    assert not model_accepts_temperature("claude-some-future-model")
    assert not model_accepts_temperature("claude-opus-6")
