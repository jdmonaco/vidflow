"""vidflow's model selection seam over aikit.

Model defaults, provider inference, model-id resolution and the
``-m/--provider/--temperature`` arguments live in aikit (single place for
every tool). This module narrows them to vidflow's two lanes and gives the
retired Anthropic lane its own message. The Anthropic lane was retired in
vidflow 0.11.0; the last working state is the ``vidflow-0.10-with-anthropic``
git tag.
"""

import argparse

import aikit
import aikit.cli

# --- Local gateway slots (the default lane) ---

DEFAULT_MODEL = aikit.DEFAULT_MODELS["local"]  # resident long-context VLM slot
LOCAL_QUICK = "quick"  # alias of the primary model since 2026-12-20

# --- Fireworks escape-hatch model IDs ---

MODEL_FIREWORKS = aikit.DEFAULT_FIREWORKS_MODEL

# The vidflow subset of aikit.PROVIDERS; vidflow rejects Anthropic by name.
PROVIDER_CHOICES = ("local", "fireworks")

ANTHROPIC_RETIRED_MESSAGE = (
    "Anthropic claude-* models are no longer supported: the Anthropic lane was "
    "retired in vidflow 0.11.0 (restore point: git tag vidflow-0.10-with-anthropic). "
    f"Use a Fireworks model (e.g. {MODEL_FIREWORKS}) or a local gateway slot."
)


def resolve_model(model: str | None = None, provider: str | None = None) -> tuple[str, str]:
    """Resolve the lane and canonical model id for a requested model.

    ``model=None`` selects the provider's default: ``primary`` for the local
    gateway, ``MODEL_FIREWORKS`` for Fireworks. Returns ``(model_id,
    provider)``. A bare Fireworks catalog name with ``provider="fireworks"``
    is expanded to its ``accounts/fireworks/models/`` path; every other id
    passes through unchanged.

    Raises:
        ValueError: If the provider is unknown or resolves to the retired
            Anthropic lane.
    """
    try:
        return aikit.resolve_model(model, provider, providers=PROVIDER_CHOICES)
    except aikit.UnsupportedProvider as e:
        if e.provider == "anthropic":
            raise ValueError(ANTHROPIC_RETIRED_MESSAGE) from None
        raise ValueError(str(e)) from None


# --- Transcription defaults ---

DEFAULT_BATCH_SIZE = 10
DEFAULT_CONTEXT_FRAMES = 3
DEFAULT_TEMPERATURE = 0.2

# Text-only polish requests carry no images, so batches can run larger
DEFAULT_POLISH_BATCH_SIZE = 20


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Add aikit's shared model selection and temperature arguments."""
    aikit.cli.add_model_args(
        parser, providers=PROVIDER_CHOICES, default_temperature=DEFAULT_TEMPERATURE
    )
