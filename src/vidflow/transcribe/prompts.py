"""Prompt constants and API configuration for transcription."""

# API request size limit (conservative, below 32MB API maximum)
MAX_REQUEST_SIZE_MB = 30
MAX_REQUEST_SIZE_BYTES = MAX_REQUEST_SIZE_MB * 1024 * 1024

# Fireworks vision requests: total base64-encoded images must stay under
# 10 MB per request and at most 120 images per request. Leave headroom on
# the size cap for the text parts of the request.
FIREWORKS_MAX_REQUEST_SIZE_MB = 9
FIREWORKS_MAX_REQUEST_SIZE_BYTES = FIREWORKS_MAX_REQUEST_SIZE_MB * 1024 * 1024
FIREWORKS_MAX_IMAGES_PER_REQUEST = 120

# Batch output budget. Fireworks reasoning models count thinking tokens
# against max_tokens, so the cloud lane gets more headroom.
DEFAULT_BATCH_MAX_TOKENS = 16000
FIREWORKS_BATCH_MAX_TOKENS = 32000

# Default maximum image dimension (Vision API optimal)
DEFAULT_MAX_DIMENSION = 1568

# Supported image formats
SUPPORTED_FORMATS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}

# Maximum tool calls per batch (safety limit for Exa citation search)
MAX_TOOL_CALLS_PER_BATCH = 20

# Jaccard overlap of query tokens above which a search is a repeat of an
# earlier one in the same batch (see VidscribeProcessor._search_with_dedup)
SEARCH_REPEAT_THRESHOLD = 0.5

# Repeated searches per batch after which the search budget is treated as
# exhausted: models that ignore the repeat notice otherwise burn the whole
# budget, and every round trip re-sends the batch's images
SEARCH_MAX_REPEATS = 3

# Tool results and instructions that keep the model from looping on searches
SEARCH_NO_RESULTS = (
    "No results found for: {query}. Do not retry this reference with reworded "
    "queries; cite it as it appears on the slide or omit the citation."
)
SEARCH_REPEAT_PREFIX = (
    "This reference was already searched in this batch (previous query: {previous}). "
    "Do not search again with reworded queries; use the result below, cite the "
    "reference as it appears on the slide, or omit it.\n\n"
)
SEARCH_NO_CANONICAL_URL = (
    "No canonical URL available (the index only has its own landing page); "
    "cite without a URL unless a DOI is given below."
)
SEARCH_BUDGET_EXHAUSTED = (
    "The citation search budget for this batch is exhausted; no further searches "
    "will be answered. Write the completed transcript now, citing unresolved "
    "references as they appear on the slides."
)
SEARCH_FINAL_INSTRUCTION = (
    "The citation search budget is exhausted. Do not call any tools. "
    "Output the completed template sections now."
)

# Exa search tool definition; the OpenAI-compatible lanes (local gateway,
# Fireworks) translate it via aikit.tool_def().
EXA_SEARCH_TOOL = {
    "name": "exa_search",
    "description": (
        "Search for academic papers and research publications. "
        "Returns title, URL, author, date, and a brief excerpt. "
        "Use this to resolve partial references seen on slides into full citations."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Search query for finding the paper. Include author names, "
                    "year, and key title words for best results."
                ),
            }
        },
        "required": ["query"],
    },
}

# Citation search prompt appended when Exa is enabled
CITATION_SEARCH_PROMPT = """
<citation-search>
While transcribing each frame, watch for references to published papers or research works.
These may appear as:
- Author-year citations (e.g., "Smith et al., 2023")
- Partial or abbreviated paper titles on slides
- DOI strings or journal references
- Reference list slides or bibliography sections
- Named methods, tools, or datasets attributed to specific papers

For each distinct reference you detect:
1. Construct a search query combining author names, year, and key title words
2. Call the `exa_search` tool to look up the full citation
3. Use the returned information to produce an accurate citation

After the visual content and speaker text for each section, if any references were detected
in that frame, add a `### References` subsection with APA-style citations:

### References
- Author, A. B., & Author, C. D. (Year). Title of the paper. *Journal Name*, volume(issue), pages. URL

Guidelines:
- Only add references actually visible or mentioned in the frame content
- Deduplicate: if a reference appeared in a previous frame, do not re-cite it
- If a search returns no useful result, include the reference as-is with "[citation not found]"
- Do not fabricate citation details — use only what the search returns or what is visible on screen
- URLs: give ONLY a canonical link — the DOI (https://doi.org/...) or the publisher's or
  journal's article page. Preprint servers (arXiv, bioRxiv, PsyArXiv, OSF) and author-hosted
  manuscript copies are also fine. NEVER cite an exa.ai link (e.g. exa.ai/library/...); that is
  the search index's own landing page, not the paper. If the search result carries no canonical
  URL, omit the URL from the citation rather than substituting one.
</citation-search>
"""

# Template-fill prompt for markdown mode
TEMPLATE_FILL_PROMPT = """
<task>
You are filling in a transcript template for a video recording. Each timestamp section
contains a corresponding video frame image and may also include pre-existing transcript text
(e.g., YouTube auto-captions). Your job is to produce polished transcript content that
combines visual analysis with any existing text.
</task>

<instructions>
For each timestamp section in the template, produce TWO clearly separated output blocks:

### 1. Visual Content (slide/presentation description)

Describe ONLY relevant presented visual content: slide bullet points, titles, graph and plot
descriptions, diagrams, equations, tables, or other substantive displayed material. Write in
concise narrative form — key points and what figures convey, not a visual inventory.

Format the entire visual content description as a Markdown blockquote: prefix every line of
it with "> " so it is visually distinct from the transcript text that follows. Keep it to a
single blockquote paragraph. Never put speaker text inside the blockquote.

- Do NOT describe faces, people, webcam feeds, or video call participant thumbnails.
- Do NOT describe screen chrome, window borders, recording indicators, or UI elements.
- If the frame shows nothing of visual interest (e.g., only a speaker's face or a blank
  screen), write "> [No slide content visible]" and move on.

### 2. Speaker Text

Use ONE of the following strategies, depending on what is available for each section:

**A. Existing transcript provided** — If the section includes `<existing-transcript>` tags,
use that text as a starting point and enhance it:

- Fix obvious speech-to-text errors using surrounding context and domain knowledge.
- Clean up filler words (um, uh, like, you know) and false starts.
- Merge sentence fragments into complete, flowing sentences.
- Add proper punctuation, capitalization, and paragraph breaks.
- Remove repeated words or stuttered phrases.
- Correct technical terminology that was misrecognized by auto-captioning.
- Preserve the speaker's meaning and technical terminology faithfully.
- Change a name or term only when the frame, the background context, or another part of the
  transcript shows the correct form. Otherwise keep it as captioned: an unfamiliar name is
  not an error, and must not be swapped for a more familiar one.
- Where the captioning clearly dropped words, write `[inaudible]` at the gap. Never guess the
  missing words.
- If a garbled phrase has no clear correct reading, keep the captioned words rather than
  rewriting them into something that reads smoothly but may mean something else.
- If the existing transcript carries speaker labels (`**Name**: ...`), they come from the
  recording's own diarized transcript and are authoritative: never rename or re-attribute
  a turn, and keep each speaker's turn as its own paragraph.

**B. Live transcription sidebar visible** — If no existing transcript is provided but a live
transcription sidebar is visible in the frame (e.g., Teams real-time transcript panel), perform
a high-fidelity re-transcription of all visible text segments. Apply the same corrections as
strategy A.

**C. No transcript source** — If neither an existing transcript nor a transcript sidebar is
visible, omit the Speaker Text section entirely.

When multiple speakers are identifiable (from visual cues, transcript context, or existing
text), provide each speaker's text in a separate paragraph, starting with the speaker's name
in bold:

**Speaker Name**: Their cleaned-up speech content continues here as a flowing paragraph...

**Other Speaker**: Their response follows in a new paragraph...

### 3. Speaker Identification (Zoom and other platforms without live transcription)

For Zoom recordings or other platforms where no live transcript sidebar is available:

- If a gallery of attendee video tiles is visible at the top or side of the screen, identify
  the current speaker by the green border (or other highlight) around their video tile.
- Report the speaker's name as shown on their tile label: `**Speaker Name** (active speaker)`
- If no attendee has a highlighted border, note `[No active speaker indicated]`.
- Do NOT describe attendees' faces or appearances — only extract the name from the tile label.
- Combine this with any visible slide content to provide context for who is presenting.

### Continuity

The output for each frame must flow coherently and continuously from the previous frame's
content provided in context. Do not repeat content already transcribed. Pick up where the
previous frame left off — continue mid-sentence if the prior context ended mid-thought.
When the same speaker continues across frames, do not re-introduce them; just continue
their text. Only start a new speaker paragraph when the speaker changes.
</instructions>

<output-format>
Output the completed template sections. Keep exact timestamp headings and image embeds.
After each image embed, on a new line, add the visual content description as a blockquote
(if any), then a blank line, then the enhanced speaker text (if any). Use this structure:

## HH:MM:SS
![[image_embed]]

> Visual content description here, or "> [No slide content visible]"

**Speaker Name**: Enhanced transcript text here...
</output-format>
"""

# Text-only polish prompt (vidflow polish / --polish)
POLISH_PROMPT = """
<task>
You are polishing the raw caption text in a video transcript template. Each timestamp
section contains an image embed reference (do not modify it) and may include raw caption
text (e.g., YouTube auto-captions or embedded subtitles) inside <existing-transcript>
tags. No video frames are provided and no visual description is wanted — clean up the
caption text only.
</task>

<instructions>
For each timestamp section that includes <existing-transcript> tags, rewrite the text:

- Fix obvious speech-to-text errors using surrounding context and domain knowledge.
- Clean up filler words (um, uh, like, you know) and false starts.
- Merge sentence fragments into complete, flowing sentences.
- Add proper punctuation, capitalization, and paragraph breaks.
- Remove repeated words or stuttered phrases.
- Correct technical terminology that was misrecognized by auto-captioning.
- Preserve the speaker's meaning and technical terminology faithfully.
- Do NOT summarize, condense, or omit content — polish it in place.
- Do NOT invent content that is not present in the caption text.
- If the caption text carries speaker labels (`**Name**: ...`), keep each label exactly as
  written and keep each speaker's turn as its own paragraph; never merge text across
  speakers. Do not add labels where the caption text has none.

For sections with no <existing-transcript> tags, output the timestamp heading and image
embed only, with no added text.

### Continuity

The polished text must flow coherently and continuously across sections. Use the
previous-section context (if provided) to resolve sentences that span section
boundaries, but do not repeat text already emitted for a previous section.
</instructions>

<output-format>
Output the completed template sections. Keep exact timestamp headings and image embeds.
After each image embed, on a new line, add the polished caption text (if any):

## HH:MM:SS
![[image_embed]]

Polished caption text here as one or more flowing paragraphs...

**Speaker Name**: Polished text for a labeled speaker turn...
</output-format>
"""

# Frontmatter generation prompt
FRONTMATTER_PROMPT = """
<task>
Generate YAML frontmatter for a transcribed workshop/meeting recording.
</task>

<instructions>
Based on the transcript content and any background context provided, generate:

1. **title**: An informative, readable title (5-10 words) capturing the main topic
2. **tags**: 3-6 single-word tags (lowercase, no spaces) for categorization
3. **created**: Today's date (provided below)
4. **description**: 1-2 sentence summary of the content

Use the background context to inform terminology, speaker names, and organizational context.
</instructions>

<output-format>
Return ONLY valid YAML (no markdown code fences), e.g.:
title: Workshop on Neural Data Integration Methods
created: 2026-01-18
tags:
  - neuroscience
  - data
  - workshop
  - bican
description: BICAN workshop session covering neural data integration approaches and tooling.
</output-format>
"""
