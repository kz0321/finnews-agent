"""Recall unresolved evidence topics for a similar, user-initiated research run."""
from datetime import date, timedelta


SEARCH_TOPICS = ("filings", "risks", "capital", "competition")
FINDING_TOPICS = {"performance": "filings", "drivers": "filings",
                  "risks": "risks", "capital": "capital"}


def known_topics(values):
    return list(dict.fromkeys(value for value in values if value in SEARCH_TOPICS))


def recall_search_priority(query, recent_runs):
    if query.report_depth != "deep":
        return None
    begin = query.as_of - timedelta(days=query.window_days - 1)
    focus = " ".join(query.focus.casefold().split())
    for run in recent_runs:
        prior = run.get("query", {})
        if (run.get("status") != "completed" or run.get("variant") != "B2"
                or run.get("dataset_kind") != "real" or prior.get("report_depth") != "deep"
                or prior.get("company") != query.company or prior.get("window_days") != query.window_days
                or " ".join(prior.get("focus", "").casefold().split()) != focus):
            continue
        try:
            cutoff = date.fromisoformat(prior["as_of"])
        except (KeyError, TypeError, ValueError):
            continue
        if not begin <= cutoff <= query.as_of:
            continue
        timing = run.get("timings", {})
        topics = known_topics([*timing.get("source_quality", {}).get("remaining_gaps", []),
                               *timing.get("unresolved_search_topics", [])])
        # The latest comparable run supersedes older gaps, including an empty list.
        return {"run_id": run["id"], "as_of": str(cutoff), "topic": topics[0]} if topics else None
    return None


def unresolved_topics(findings, accepted_ids):
    resolved = {FINDING_TOPICS.get(f.category) for f in findings if f.id in accepted_ids}
    return known_topics(FINDING_TOPICS.get(f.category) for f in findings
                        if f.id not in accepted_ids and FINDING_TOPICS.get(f.category) not in resolved)
