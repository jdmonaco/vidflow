"""Checks made before a capture or post-processing run does any work.

aikit reports facts about a model (``aikit.check_model``); this module holds
vidflow's policy on them. A model that is known to be wrong stops the run
before a video is downloaded. A lookup that could not be made never does.
"""

import sys
from dataclasses import dataclass

from .cli_common import ExitCode, OperationResult

# What each post-processing step cannot work without
STEP_REQUIRES = {"transcribe": ("chat", "vision"), "polish": ("chat",)}

_CAPABILITY_LABELS = {"chat": "chat", "vision": "image input"}


@dataclass
class Preflight:
    """Outcome of :func:`preflight`; ``error`` set means do not start."""

    error: OperationResult | None = None
    exit_code: ExitCode = ExitCode.SUCCESS
    citations: bool = True


def _reject(message: str, suggestions: tuple[str, ...], exit_code: ExitCode) -> Preflight:
    if suggestions:
        message += f". Did you mean: {', '.join(suggestions)}?"
    return Preflight(
        error=OperationResult(success=False, message=message, errors=[message]),
        exit_code=exit_code,
    )


def preflight(
    step: str,
    model: str | None,
    provider: str | None,
    dry_run: bool = False,
    quiet: bool = False,
) -> Preflight:
    """Validate the lane, API key, and any explicitly requested model.

    Only an explicit ``model`` is looked up; the provider defaults are
    trusted. An id the gateway does not list is an error, because the gateway
    would answer 404. The Fireworks listing may omit custom deployments, so
    there it is only a warning. A dry run needs no API key.
    """
    import aikit

    from .models_config import resolve_model
    from .transcribe import resolve_api_key

    def notice(text: str) -> None:
        print(text, file=sys.stderr)

    try:
        model_id, lane = resolve_model(model, provider)
    except ValueError as e:
        return _reject(str(e), (), ExitCode.ERROR)
    api_key, key_error = resolve_api_key(model_id, lane)
    if key_error and not dry_run:
        return Preflight(error=key_error, exit_code=ExitCode.ERROR)
    if model is None:
        return Preflight()

    requires = STEP_REQUIRES[step]
    optional = ("tools",) if step == "transcribe" else ()
    check = aikit.check_model(model_id, lane, requires=requires + optional, api_key=api_key)

    if check.status == "unknown":
        return Preflight()
    if check.status == "not_found":
        if lane == "local":
            return _reject(
                f"Model {model_id!r} is not on the local gateway",
                check.suggestions,
                ExitCode.USAGE_ERROR,
            )
        hint = f" Similar: {', '.join(check.suggestions)}." if check.suggestions else ""
        notice(f"Warning: {model_id} is not in the Fireworks model list; trying it anyway.{hint}")
        return Preflight()

    lacking = [_CAPABILITY_LABELS[cap] for cap in check.missing if cap in requires]
    if lacking:
        return _reject(
            f"Model {model_id!r} does not support {' or '.join(lacking)}, " f"which {step} needs",
            check.suggestions,
            ExitCode.USAGE_ERROR,
        )
    if check.info.loaded is False and not dry_run and not quiet:
        notice(f"{model_id} is not loaded; the gateway will load it on first use.")
    citations = "tools" not in check.missing
    if not citations and not quiet:
        notice(f"{model_id} does not support tool calls; citation search is off.")
    return Preflight(citations=citations)
