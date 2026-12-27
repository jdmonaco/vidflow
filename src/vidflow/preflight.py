"""Checks made before a capture or post-processing run does any work.

aikit reports facts about a model (``aikit.check_model``) and turns them into
a verdict under the shared policy (``aikit.evaluate_check``); this module
formats that verdict as vidflow results and notices. A model that is known
to be wrong stops the run before a video is downloaded. A lookup that could
not be made never does.
"""

import sys
from dataclasses import dataclass

import aikit

from .cli_common import ExitCode, OperationResult

# What each post-processing step cannot work without
STEP_REQUIRES = {"transcribe": ("chat", "vision"), "polish": ("chat",)}


@dataclass
class Preflight:
    """Outcome of :func:`preflight`; ``error`` set means do not start."""

    error: OperationResult | None = None
    exit_code: ExitCode = ExitCode.SUCCESS
    citations: bool = True


def _reject(message: str, exit_code: ExitCode) -> Preflight:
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
    trusted. A dry run needs no API key.
    """
    from .models_config import resolve_model
    from .transcribe import resolve_api_key

    def notice(text: str) -> None:
        print(text, file=sys.stderr)

    try:
        model_id, lane = resolve_model(model, provider)
    except ValueError as e:
        return _reject(str(e), ExitCode.ERROR)
    api_key, key_error = resolve_api_key(model_id, lane)
    if key_error and not dry_run:
        return Preflight(error=key_error, exit_code=ExitCode.ERROR)
    if model is None:
        return Preflight()

    requires = STEP_REQUIRES[step]
    # Tool support only affects citation search, so it is checked, not required
    optional = ("tools",) if step == "transcribe" else ()
    check = aikit.check_model(model_id, lane, requires=requires + optional, api_key=api_key)
    verdict = aikit.evaluate_check(check, requires, purpose=step)
    if verdict.blocking:
        return _reject(verdict.blocking, ExitCode.USAGE_ERROR)
    for warning in verdict.warnings:
        notice(f"Warning: {warning}")
    if not dry_run and not quiet:
        for text in verdict.notices:
            notice(text)
    citations = "tools" not in check.missing
    if not citations and not quiet:
        notice(f"{model_id} does not support tool calls; citation search is off.")
    return Preflight(citations=citations)
