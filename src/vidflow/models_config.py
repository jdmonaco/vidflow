"""Model selection defaults and CLI argument helpers.

Single source of truth for model defaults, provider inference, and shared
argparse argument definitions. Local inference (the ampere-gateway slots,
via aikit) is the default. The cloud lane uses the OpenAI-compatible
Fireworks endpoint (any model id containing ``/``, e.g.
``accounts/fireworks/models/deepseek-v4p1-flash-1214``; a bare catalog name
with ``--provider fireworks``).

The Anthropic lane was retired in vidflow 0.11.0; the last working state is
the ``vidflow-0.10-with-anthropic`` git tag.
"""

import argparse

# --- Local gateway slots (the default lane) ---

DEFAULT_MODEL = "primary"  # resident long-context VLM slot
LOCAL_QUICK = "quick"  # resident secondary; small local tasks

# --- Fireworks escape-hatch model IDs ---

MODEL_FIREWORKS = "accounts/fireworks/models/deepseek-v4p1-flash-1214"

# Kept in sync with the vidflow subset of aikit.PROVIDERS (not imported at
# module scope so CLI startup stays free of the openai SDK import). aikit
# still knows "anthropic" for other tools; vidflow rejects it below.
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
    import aikit

    if model is None:
        resolved_provider = provider or "local"
        if resolved_provider == "anthropic":
            raise ValueError(ANTHROPIC_RETIRED_MESSAGE)
        if resolved_provider not in PROVIDER_CHOICES:
            raise ValueError(f"unknown provider {resolved_provider!r}")
        model = MODEL_FIREWORKS if resolved_provider == "fireworks" else DEFAULT_MODEL
    else:
        resolved_provider = aikit.provider_for(model, provider)
        if resolved_provider == "anthropic":
            raise ValueError(ANTHROPIC_RETIRED_MESSAGE)
    return aikit.normalize_model_id(model, resolved_provider), resolved_provider


# --- Transcription defaults ---

DEFAULT_BATCH_SIZE = 10
DEFAULT_CONTEXT_FRAMES = 3
DEFAULT_TEMPERATURE = 0.2

# Text-only polish requests carry no images, so batches can run larger
DEFAULT_POLISH_BATCH_SIZE = 20


def add_model_args(parser: argparse.ArgumentParser) -> None:
    """Add model selection and temperature arguments to a parser.

    -m/--model is deliberately open (no choices=): gateway slot ids must
    survive server-side evolution, and a typo'd slot yields a clean 404
    from the gateway. --provider forces a lane when inference from the
    model name is not wanted.
    """
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            f"Model: a gateway slot id (primary, quick, ...) for local "
            f"inference, or an accounts/.../models/... id for Fireworks "
            f"(default: {DEFAULT_MODEL} for local, {MODEL_FIREWORKS} "
            f"with --provider fireworks)"
        ),
    )
    parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default=None,
        help=(
            "Force a provider instead of inferring it from the model name "
            "(needed for a bare Fireworks catalog name, e.g. "
            "--provider fireworks -m deepseek-v4p1-flash-1214)"
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )
