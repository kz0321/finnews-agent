"""Evidence reader and publication timeline built only from a saved run."""
from __future__ import annotations

import html


def highlighted_html(text, passage, quotation="", *, full=False, radius=450):
    """Escape ALL source text before adding trusted marks; offsets remain verbatim.

    passage is a validated (start, end) span in the supplied snapshot. A quotation
    is highlighted only inside that passage, never by a model-supplied offset.
    """
    start, end = passage
    if not 0 <= start < end <= len(text):
        raise ValueError("Evidence span is outside its original text")
    left, right = (0, len(text)) if full else (max(0, start - radius), min(len(text), end + radius))
    quote_start = text.find(quotation, start, end) if quotation.strip() else -1
    quote_end = quote_start + len(quotation) if quote_start >= 0 else -1
    boundaries = sorted({left, right, start, end, *([quote_start, quote_end] if quote_start >= 0 else [])})
    parts = []
    for a, b in zip(boundaries, boundaries[1:]):
        segment = html.escape(text[a:b])
        if quote_start >= 0 and quote_start <= a and b <= quote_end:
            segment = f'<mark class="exact-quote">{segment}</mark>'
        elif start <= a and b <= end:
            segment = f'<mark class="evidence-passage">{segment}</mark>'
        parts.append(segment)
    prefix, suffix = ("…\n" if left else ""), ("\n…" if right < len(text) else "")
    return '<div class="original-text">' + prefix + "".join(parts) + suffix + "</div>"


def reader_document(chunk, sources):
    """Return original text/span; reject mismatched snapshots instead of highlighting incorrectly."""
    source = next((s for s in sources if s.id == chunk.source_id), None)
    if source is None:
        return chunk.text, (0, len(chunk.text)), False
    if source.text[chunk.start:chunk.end] != chunk.text:
        raise ValueError("Saved evidence does not match its original source")
    header = chunk.table_header
    if header and (not header.start < header.end <= chunk.start or
                   source.text[header.start:header.end] != header.text):
        raise ValueError("Saved table header does not match its original source")
    return source.text, (chunk.start, chunk.end), True
