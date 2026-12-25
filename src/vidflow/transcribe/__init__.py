"""Transcription module for vidflow (formerly vidscribe).

Provides AI transcription of video frame snapshots from vidcapture markdown
files (local gateway by default, Fireworks over the OpenAI-compatible API),
plus a text-only polish mode that cleans up raw caption text without sending
frames.
"""

from pathlib import Path

from vidflow.transcribe.models import TimestampSection, VidcaptureDocument
from vidflow.transcribe.parser import (
    merge_vidcapture_documents,
    parse_vidcapture_markdown,
    resolve_image_path,
)
from vidflow.transcribe.processor import VidscribeProcessor
from vidflow.transcribe.image import (
    find_magick_command,
    get_image_dimensions,
    resize_image,
)
from vidflow.transcribe.output import (
    archive_capture,
    determine_output_path,
    handle_existing_output,
    load_context_files,
    sanitize_filename,
    shorten_path,
)
from vidflow.models_config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONTEXT_FRAMES,
    DEFAULT_POLISH_BATCH_SIZE,
    DEFAULT_TEMPERATURE,
)
from vidflow.transcribe.prompts import (
    CITATION_SEARCH_PROMPT,
    DEFAULT_MAX_DIMENSION,
    EXA_SEARCH_TOOL,
    FRONTMATTER_PROMPT,
    MAX_REQUEST_SIZE_BYTES,
    MAX_REQUEST_SIZE_MB,
    MAX_TOOL_CALLS_PER_BATCH,
    POLISH_PROMPT,
    SUPPORTED_FORMATS,
    TEMPLATE_FILL_PROMPT,
)


def _resolve_lane(model, provider):
    """Resolve the lane, returning ((model, provider), error_result)."""
    from vidflow.cli_common import OperationResult
    from vidflow.models_config import resolve_model

    try:
        return resolve_model(model, provider), None
    except ValueError as e:
        return None, OperationResult(success=False, message=str(e), errors=[str(e)])


def resolve_api_key(model, provider=None):
    """Resolve the API key for the chosen lane.

    Returns (api_key, error_result). The key is required only on the
    Fireworks lane (any model id with a path or ``--provider fireworks``):
    ``FIREWORKS_API_KEY``. The local gateway needs none.

    Raises:
        ValueError: If the model resolves to the retired Anthropic lane.
    """
    import os

    import aikit

    from vidflow.cli_common import OperationResult
    from vidflow.models_config import ANTHROPIC_RETIRED_MESSAGE

    resolved = aikit.provider_for(model, provider)
    if resolved == "anthropic":
        raise ValueError(ANTHROPIC_RETIRED_MESSAGE)
    if resolved != "fireworks":
        return None, None
    api_key = os.environ.get("FIREWORKS_API_KEY")
    if not api_key:
        return None, OperationResult(
            success=False,
            message="FIREWORKS_API_KEY environment variable not set",
            errors=["FIREWORKS_API_KEY is required for Fireworks models"],
        )
    return api_key, None


def merge_frontmatter(original_yaml, generated):
    """Merge generated frontmatter over the capture's original frontmatter.

    Original keys (source, published, author, ...) are preserved; the
    generated keys win for the fields the generator owns (title, created,
    description), and tag lists are unioned. An empty or unparseable
    original yields the generated dict unchanged.
    """
    import yaml

    try:
        original = yaml.safe_load(original_yaml) if original_yaml else None
    except yaml.YAMLError:
        original = None
    if not isinstance(original, dict):
        return generated

    merged = {**original, **generated}
    orig_tags = original.get("tags")
    gen_tags = generated.get("tags")
    if isinstance(orig_tags, list) and isinstance(gen_tags, list):
        merged["tags"] = orig_tags + [t for t in gen_tags if t not in orig_tags]
    return merged


def _archive_inputs(input_paths, output_path, keep_capture) -> list:
    """Move the input capture notes to transcripts/ unless told to keep them.

    Runs before the output is written so an output that lands on the
    input's own path (same title) replaces it cleanly.
    """
    if keep_capture:
        return []
    return [archive_capture(Path(p)) for p in input_paths]


def _archived_note(archived) -> str:
    if not archived:
        return ""
    return f" (capture moved to {archived[0].parent.name}/)"


def _damage_note(processor, outcome: str) -> str:
    """Result-message suffix naming sections whose captions the model damaged."""
    if not processor.damaged_timestamps:
        return ""
    return f"; captions lost or misplaced at {', '.join(processor.damaged_timestamps)} ({outcome})"


def transcribe_markdown(
    input_paths,
    output=None,
    title=None,
    context_files=None,
    model=None,
    batch_size=DEFAULT_BATCH_SIZE,
    context_frames=DEFAULT_CONTEXT_FRAMES,
    temperature=DEFAULT_TEMPERATURE,
    max_dimension=DEFAULT_MAX_DIMENSION,
    provider=None,
    auto_confirm=False,
    dry_run=False,
    estimate_only=False,
    json_output=False,
    keep_capture=False,
    citations=True,
):
    """Transcribe vidcapture markdown files with OperationResult output.

    Multiple inputs are merged into a single output. Each input capture
    note is then moved into its sibling transcripts/ folder (see
    ``archive_capture``) unless ``keep_capture`` is set, so the folder
    holds one note per video. ``citations=False`` turns citation search
    off even when an Exa key is set. Used by the vidflow CLI layer.
    """
    import os

    from vidflow.cli_common import OperationResult

    lane, lane_error = _resolve_lane(model, provider)
    if lane_error:
        return lane_error
    model, provider = lane
    api_key, key_error = resolve_api_key(model, provider)
    if key_error:
        return key_error

    exa_api_key = os.environ.get("EXA_API_KEY") if citations else None

    try:
        documents = [parse_vidcapture_markdown(p) for p in input_paths]
        document = merge_vidcapture_documents(documents)
        total_sections = len(document.sections)

        background_context = ""
        if context_files:
            background_context = load_context_files(context_files)

        processor = VidscribeProcessor(
            api_key=api_key,
            model=model,
            temperature=temperature,
            batch_size=batch_size,
            context_frames=context_frames,
            max_dimension=max_dimension,
            background_context=background_context,
            json_output=json_output,
            exa_api_key=exa_api_key,
            provider=provider,
        )

        if estimate_only:
            estimate = processor.estimate_tokens(document.sections)
            return OperationResult(
                success=True,
                message=f"Estimated {estimate:,} tokens for {total_sections} sections",
                data={"estimate": estimate, "sections": total_sections},
            )

        if dry_run:
            return OperationResult(
                success=True,
                message=f"Would transcribe {total_sections} sections from {len(input_paths)} file(s)",
                data={
                    "sections": total_sections,
                    "input_files": [str(p) for p in input_paths],
                    "model": model,
                    "batch_size": batch_size,
                },
            )

        transcript_text, frontmatter_data = processor.process_all(document)
        frontmatter_data = merge_frontmatter(document.frontmatter, frontmatter_data)

        if title:
            frontmatter_data["title"] = title
        else:
            title = frontmatter_data.get("title", "Untitled")

        output_path = determine_output_path(
            input_path=document.source_path,
            title=title,
            explicit_output=output,
        )

        import yaml

        fm_yaml = yaml.dump(frontmatter_data, default_flow_style=False, sort_keys=False).strip()
        final_md = f"---\n{fm_yaml}\n---\n\n"
        # Merged outputs carry an H1 per original file in the transcript
        # body; the overall title lives in frontmatter only
        if len(input_paths) == 1:
            final_md += f"# {title}\n\n"
        final_md += transcript_text

        archived = _archive_inputs(input_paths, output_path, keep_capture)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(final_md, encoding="utf-8")

        return OperationResult(
            success=True,
            message=f"Transcribed {total_sections} sections to {output_path}"
            + _archived_note(archived)
            + _damage_note(processor, "check against the capture"),
            data={
                "output_path": str(output_path),
                "archived": [str(p) for p in archived],
                "damaged_sections": processor.damaged_timestamps,
                "sections": total_sections,
                "title": title,
                "model": model,
            },
        )

    except Exception as e:
        return OperationResult(
            success=False,
            message=f"Transcription failed: {e}",
            errors=[str(e)],
        )


def polish_target(input_path: Path, output: Path | None = None) -> Path:
    """Resolve where a polished note is written.

    No output means in place; a directory (existing, or spelled with a
    trailing separator) receives a file of the input's own name; anything
    else is the output file itself.
    """
    import os

    if output is None:
        return Path(input_path).resolve()
    if output.is_dir() or str(output).endswith(os.sep):
        return output.resolve() / Path(input_path).name
    return output.resolve()


def polish_markdown(
    input_path,
    output=None,
    context_files=None,
    model=None,
    batch_size=DEFAULT_POLISH_BATCH_SIZE,
    context_frames=DEFAULT_CONTEXT_FRAMES,
    temperature=DEFAULT_TEMPERATURE,
    provider=None,
    auto_confirm=False,
    dry_run=False,
    estimate_only=False,
    json_output=False,
    keep_capture=False,
):
    """Polish raw caption text in one vidcapture markdown file (text-only).

    Sends the collated caption text — YouTube auto-captions, a sidecar
    .vtt, or embedded subtitles — to the configured model for cleanup
    (speech-to-text errors, filler words, punctuation, paragraphing)
    without sending any frame images. Sections without caption text pass
    through unchanged.

    Polish only improves its input: the note's frontmatter, title, and
    preamble (video embed, description) are preserved verbatim, only the
    section text is replaced, and nothing is merged, retitled, or
    generated. The result is written in place by default; ``output`` (a
    file, or a directory receiving the input's own filename, see
    ``polish_target``) writes the polished copy elsewhere, after which the
    raw capture moves to transcripts/ unless ``keep_capture`` is set (see
    ``archive_capture``).
    """
    import re

    from vidflow.cli_common import OperationResult

    lane, lane_error = _resolve_lane(model, provider)
    if lane_error:
        return lane_error
    model, provider = lane
    api_key, key_error = resolve_api_key(model, provider)
    if key_error:
        return key_error

    input_path = Path(input_path)
    target = polish_target(input_path, output)
    in_place = target == input_path.resolve()

    try:
        document = parse_vidcapture_markdown(input_path)
        total_sections = len(document.sections)
        sections_with_text = sum(1 for s in document.sections if s.existing_text)

        if sections_with_text == 0:
            return OperationResult(
                success=False,
                message=f"No caption text found to polish in {input_path.name} "
                "(frames-only capture?)",
                errors=[
                    "Polish requires caption text in the capture markdown; "
                    "use transcribe for frames-only captures"
                ],
            )

        background_context = ""
        if context_files:
            background_context = load_context_files(context_files)

        processor = VidscribeProcessor(
            api_key=api_key,
            model=model,
            temperature=temperature,
            batch_size=batch_size,
            context_frames=context_frames,
            background_context=background_context,
            json_output=json_output,
            provider=provider,
            text_only=True,
        )

        if estimate_only:
            estimate = processor.estimate_tokens(document.sections)
            return OperationResult(
                success=True,
                message=f"Estimated {estimate:,} tokens for {total_sections} sections",
                data={"estimate": estimate, "sections": total_sections},
            )

        where = "in place" if in_place else f"to {target}"
        if dry_run:
            return OperationResult(
                success=True,
                message=(
                    f"Would polish {sections_with_text} of {total_sections} "
                    f"sections of {input_path.name} {where}"
                ),
                data={
                    "sections": total_sections,
                    "sections_with_text": sections_with_text,
                    "input_file": str(input_path),
                    "in_place": in_place,
                    "target": str(target),
                    "model": model,
                    "batch_size": batch_size,
                },
            )

        transcript_text, _ = processor.process_all(document, with_frontmatter=False)

        original = input_path.read_text(encoding="utf-8")
        first_section = re.search(r"^##\s+\d{2}:\d{2}:\d{2}\s*$", original, re.MULTILINE)
        # The parser found sections, so the heading must be present
        prefix = original[: first_section.start()].rstrip()
        final_md = f"{prefix}\n\n{transcript_text}"

        archived = [] if in_place else _archive_inputs([input_path], target, keep_capture)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(final_md, encoding="utf-8")

        return OperationResult(
            success=True,
            message=(
                f"Polished {sections_with_text} of {total_sections} sections {where}"
                + ("" if not in_place else f": {target}")
                + _archived_note(archived)
                + _damage_note(processor, "original captions kept")
            ),
            data={
                "output_path": str(target),
                "archived": [str(p) for p in archived],
                "damaged_sections": processor.damaged_timestamps,
                "sections": total_sections,
                "sections_with_text": sections_with_text,
                "in_place": in_place,
                "model": model,
            },
        )

    except Exception as e:
        return OperationResult(
            success=False,
            message=f"Polish failed for {input_path.name}: {e}",
            errors=[str(e)],
        )


__all__ = [
    # Models
    "TimestampSection",
    "VidcaptureDocument",
    # Parser
    "parse_vidcapture_markdown",
    "merge_vidcapture_documents",
    "resolve_image_path",
    # Processor
    "VidscribeProcessor",
    # Image
    "find_magick_command",
    "get_image_dimensions",
    "resize_image",
    # Output
    "determine_output_path",
    "handle_existing_output",
    "load_context_files",
    "sanitize_filename",
    "shorten_path",
    # Prompts/Constants
    "CITATION_SEARCH_PROMPT",
    "DEFAULT_MAX_DIMENSION",
    "EXA_SEARCH_TOOL",
    "FRONTMATTER_PROMPT",
    "MAX_REQUEST_SIZE_BYTES",
    "MAX_REQUEST_SIZE_MB",
    "MAX_TOOL_CALLS_PER_BATCH",
    "POLISH_PROMPT",
    "SUPPORTED_FORMATS",
    "TEMPLATE_FILL_PROMPT",
    # Convenience wrappers
    "resolve_api_key",
    "merge_frontmatter",
    "transcribe_markdown",
    "polish_markdown",
]
