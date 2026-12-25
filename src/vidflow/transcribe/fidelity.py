"""Check that a model response kept the captions it was given.

A response can be well formed and still be wrong: every heading present and
every slide described, but the speech dropped, or shifted into neighboring
sections. Comparing each section with its own captions catches both.
"""

import re

from vidflow.transcribe.models import TimestampSection

# Observed on a 12-frame capture: sections of sound transcripts keep about
# 80% or more of their distinct caption words, lost or shifted ones under 40%
MIN_CAPTION_RECALL = 0.5

# Too few distinct words to judge: one edit would swing the ratio
MIN_CAPTION_WORDS = 12


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def caption_recall(caption: str, content: str) -> float | None:
    """Share of the caption's distinct words present in the section's speech.

    Slide descriptions (blockquote lines) do not count as speech. Returns
    None when the caption is too short to judge.
    """
    expected = _words(caption)
    if len(expected) < MIN_CAPTION_WORDS:
        return None
    speech = "\n".join(ln for ln in content.splitlines() if not ln.lstrip().startswith(">"))
    return len(expected & _words(speech)) / len(expected)


def damaged_sections(sections: list[TimestampSection], contents: list[str]) -> list[int]:
    """Indexes of sections whose captions are mostly missing from their content."""
    damaged = []
    for i, (section, content) in enumerate(zip(sections, contents)):
        recall = caption_recall(section.existing_text, content)
        if recall is not None and recall < MIN_CAPTION_RECALL:
            damaged.append(i)
    return damaged
