"""Evidence reader and publication timeline built only from a saved run."""
from __future__ import annotations

import html
from dataclasses import dataclass
from datetime import date, timedelta

from .store import valid_chunk_offsets


@dataclass(frozen=True)
class TimelineEntry:
    source_id: str
    title: str
    url: str
    published_at: date
    background: bool
    finding_ids: tuple[str, ...]
    chunk_id: str | None


def publication_timeline(record, chunks, sources):
    """One entry per source, not an inferred event date or deduplicated event."""
    pool = set(record.query.source_ids)
    source_map = {s.id: s for s in sources if s.id in pool and s.company == record.query.company}
    by_source = {}
    for chunk in chunks:
        if chunk.source_id in pool and chunk.company == record.query.company:
            by_source.setdefault(chunk.source_id, []).append(chunk)
    # Older run bundles have chunks but no separate source files.
    metadata = dict(source_map)
    for sid, group in by_source.items():
        metadata.setdefault(sid, group[0])
    findings = record.brief.findings if record.brief else []
    begin = record.query.as_of - timedelta(days=record.query.window_days - 1)
    entries = []
    for sid, source in metadata.items():
        if source.published_at is None or source.published_at > record.query.as_of:
            continue
        group = by_source.get(sid, [])
        cited = [c for c in group if any(c.id in f.evidence_ids for f in findings)]
        preferred = cited or [c for c in group if c.id in record.selected_ids] or group
        entries.append(TimelineEntry(sid, source.title, source.url, source.published_at,
            source.published_at < begin, tuple(f.id for f in findings
                if any(c.id in f.evidence_ids for c in group)), preferred[0].id if preferred else None))
    return sorted(entries, key=lambda e: (e.published_at, e.source_id))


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
    if not valid_chunk_offsets(chunk, source):
        raise ValueError("Saved evidence does not match its original source")
    return source.text, (chunk.start, chunk.end), True
