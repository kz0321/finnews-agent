"""Application entry points shared by CLI and Streamlit."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .demo import DemoProvider
from .models import Query, Source
from .pipeline import Pipeline, render_brief
from .retrieval import HashEncoder, MiniLMEncoder, Retriever, build_chunks
from .store import EvidenceStore

ROOT = Path(__file__).resolve().parents[2]
DEMO_DATASET = ROOT / "data" / "demo" / "dataset.json"


def data_dir():
    load_dotenv(ROOT / ".env", override=False)
    path = Path(os.getenv("FINNEWS_DATA_DIR", str(ROOT / "runtime")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_corpus(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or not isinstance(data.get("sources"), list)
            or not isinstance(data.get("queries"), list) or not data["queries"]
            or any(not isinstance(row, dict) for row in data["sources"] + data["queries"])):
        raise ValueError("Corpus needs sources and a nonempty list of queries")
    sources = [Source.model_validate({k: v for k, v in row.items() if k in Source.model_fields})
               for row in data["sources"]]
    queries = [Query.model_validate({k: v for k, v in row.items() if k in Query.model_fields})
               for row in data.get("queries", [])]
    return data, sources, queries


async def research(query, sources, *, variant="B2", demo=False, dataset_kind="real", output_dir=None,
                   encoder=None, provider=None, progress=None, total_timeout_seconds=240):
    load_dotenv(ROOT / ".env", override=False)
    preparation_started = time.perf_counter()
    if total_timeout_seconds <= 0:
        raise ValueError("Research timeout must be positive")
    if progress:
        progress("prepare")
    if demo and dataset_kind == "real":
        raise ValueError("Demo provider cannot produce research labeled real")
    root = Path(output_dir) if output_dir else data_dir()
    root.mkdir(parents=True, exist_ok=True)
    store = EvidenceStore(root / "evidence.sqlite")
    if not query.source_ids or len(set(query.source_ids)) != len(query.source_ids):
        raise ValueError("An explicit, unique candidate pool is required")
    source_map = {s.id: s for s in sources}
    if len(source_map) != len(sources):
        raise ValueError("Source IDs must be unique in an imported corpus")
    if not set(query.source_ids).issubset(source_map):
        raise ValueError("Candidate pool contains unknown source IDs")
    pool = [source_map[i] for i in query.source_ids]
    if any(s.company != query.company for s in pool):
        raise ValueError("Candidate pool contains another company's source")
    encoder = encoder or (HashEncoder() if demo else MiniLMEncoder())
    chunks = []
    for source in pool:
        store.upsert_source(source)
        chunks.extend(build_chunks(source, tokenizer=encoder.tokenizer))
    store.save_chunks(chunks)
    retriever = Retriever(chunks, encoder, root / "vectors")
    if provider is None:
        if demo:
            provider = DemoProvider()
        else:
            from .providers import HostedProvider
            provider = HostedProvider.from_env()
    preparation_seconds = time.perf_counter() - preparation_started
    stage_timeout = getattr(getattr(provider, "config", None), "timeout", 90)
    # Synchronous CPU preparation cannot be force-cancelled. Account for it before
    # starting hosted requests, and retain a structured timeout result if exhausted.
    remaining = max(0.000001, total_timeout_seconds - preparation_seconds)
    pipeline = Pipeline(retriever, provider, store=store, timeout_seconds=stage_timeout,
                        total_timeout_seconds=remaining, progress=progress)
    record = await pipeline.run(query, variant=variant, dataset_kind=dataset_kind,
                                source_snapshots={s.id: s.snapshot_hash for s in pool})
    record.timings["preparation_seconds"] = round(preparation_seconds, 4)
    record.timings["retrieval"] = getattr(retriever, "events", [])
    record.timings["pipeline_seconds"] = record.timings["total_seconds"]
    record.timings["total_seconds"] = round(time.perf_counter() - preparation_started, 4)
    store.save_run(record.model_dump(mode="json"))
    target = root / "runs" / record.id
    target.mkdir(parents=True, exist_ok=True)
    (target / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (target / "chunks.json").write_text(json.dumps([c.model_dump(mode="json") for c in chunks], indent=2), encoding="utf-8")
    (target / "sources.json").write_text(json.dumps(
        [s.model_dump(mode="json") for s in pool], ensure_ascii=False, indent=2), encoding="utf-8")
    (target / "brief.md").write_text(render_brief(record, chunks), encoding="utf-8")
    return record, chunks, target


def load_run(root, run_id):
    """Load only a saved run's own evidence, never the current global corpus."""
    from .models import Chunk, RunRecord

    if not run_id or any(c not in "0123456789abcdef" for c in run_id) or len(run_id) != 32:
        raise ValueError("Invalid run ID")
    target = Path(root) / "runs" / run_id
    record = RunRecord.model_validate_json((target / "run.json").read_text(encoding="utf-8"))
    if record.id != run_id:
        raise ValueError("Saved run ID does not match its directory")
    chunks = [Chunk.model_validate(row) for row in json.loads((target / "chunks.json").read_text(encoding="utf-8"))]
    source_path = target / "sources.json"
    sources = [Source.model_validate(row) for row in json.loads(source_path.read_text(encoding="utf-8"))] if source_path.exists() else []
    if record.source_snapshots and {s.id: s.snapshot_hash for s in sources} != record.source_snapshots:
        raise ValueError("Saved source snapshots do not match this run")
    mapping = {s.id: s for s in sources}
    chunk_ids = {c.id for c in chunks}
    referenced = set(record.selected_ids) | set(record.initial_selected_ids)
    if record.brief:
        referenced.update(cid for f in record.brief.findings for cid in f.evidence_ids)
    if len(chunk_ids) != len(chunks) or not referenced.issubset(chunk_ids):
        raise ValueError("Saved run references missing or duplicate evidence")
    if mapping and any(c.source_id not in mapping or mapping[c.source_id].text[c.start:c.end] != c.text
                       or any(getattr(c, key) != getattr(mapping[c.source_id], key)
                              for key in ("company", "url", "title", "published_at")) for c in chunks):
        raise ValueError("Saved chunks do not match this run's original sources")
    return record, chunks, sources, str(target)
