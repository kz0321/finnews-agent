"""Application entry points shared by CLI and Streamlit."""
from __future__ import annotations

import json
import hashlib
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from .demo import DemoProvider
from .models import Query, Source
from .pipeline import Pipeline, render_brief
from .retrieval import HashEncoder, MiniLMEncoder, Retriever, build_chunks
from .store import EvidenceStore, valid_chunk_offsets

ROOT = Path(__file__).resolve().parents[2]
DEMO_DATASET = ROOT / "data" / "demo" / "dataset.json"


def data_dir():
    load_dotenv(ROOT / ".env", override=False)
    path = Path(os.getenv("FINNEWS_DATA_DIR", str(ROOT / "runtime")))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_corpus(path):
    return parse_corpus(Path(path).read_text(encoding="utf-8"))


def parse_corpus(payload):
    data = json.loads(payload)
    if (not isinstance(data, dict) or not isinstance(data.get("sources"), list)
            or not isinstance(data.get("queries"), list) or not data["queries"]
            or any(not isinstance(row, dict) for row in data["sources"] + data["queries"])):
        raise ValueError("Corpus needs sources and a nonempty list of queries")
    sources = [Source.model_validate({k: v for k, v in row.items() if k in Source.model_fields})
               for row in data["sources"]]
    queries = [Query.model_validate({k: v for k, v in row.items() if k in Query.model_fields})
               for row in data.get("queries", [])]
    return data, sources, queries


def collection_cache_path(root, query, domains=(), *, priority_topic=None):
    from .collect import COLLECTOR_VERSION
    payload = {"collector": COLLECTOR_VERSION, "company": query.company, "depth": query.report_depth,
               "as_of": str(query.as_of), "window_days": query.window_days,
               "focus": query.focus, "domains": sorted(domains)}
    if priority_topic:
        payload["priority_topic"] = priority_topic
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]
    return Path(root) / "collection-cache" / f"{digest}.json"


def load_collection_cache(root, query, domains=(), *, priority_topic=None):
    from .collect import issuer_matches

    path = collection_cache_path(root, query, domains, priority_topic=priority_topic)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sources = [Source.model_validate(row) for row in data.get("sources", [])]
        return [source for source in sources if source.company == query.company
                and issuer_matches(query.company, source.url, source.text)] or None
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def save_collection_cache(root, query, sources, domains=(), *, priority_topic=None):
    path = collection_cache_path(root, query, domains, priority_topic=priority_topic)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"query": query.model_dump(mode="json"),
        "domains": list(domains), "sources": [s.model_dump(mode="json") for s in sources]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    return path


async def research(query, sources, *, variant="B2", demo=False, dataset_kind="real", output_dir=None,
                   encoder=None, provider=None, progress=None, allow_partial=False, financial_data=None,
                   collection_audit=None, memory_priority=None, total_timeout_seconds=240):
    load_dotenv(ROOT / ".env", override=False)
    preparation_started = time.perf_counter()
    if total_timeout_seconds <= 0:
        raise ValueError("Research timeout must be positive")
    if demo and dataset_kind == "real":
        raise ValueError("Demo provider cannot produce research labeled real")
    root = Path(output_dir) if output_dir else data_dir()
    root.mkdir(parents=True, exist_ok=True)
    store = EvidenceStore(root / "evidence.sqlite")

    def notify(event, message, **details):
        if progress:
            try:
                progress({"event": event, "message": message, **details})
            except Exception:
                pass

    notify("prepare", "正在准备研究资料和本地存储")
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
    issuer_rejected = 0
    if dataset_kind == "real":
        from .collect import issuer_matches
        eligible = [s for s in pool if issuer_matches(query.company, s.url, s.text)]
        issuer_rejected = len(pool) - len(eligible)
        if issuer_rejected:
            notify("issuer_filter", f"已排除 {issuer_rejected} 份发行人不匹配或无法核实的港交所公告")
            pool = eligible
            query = query.model_copy(update={"source_ids": [s.id for s in pool]})
            if not pool:
                raise ValueError("当前资料均未通过发行人校验，请补充目标公司的原始公告")
    quality = None
    if dataset_kind == "real" and query.report_depth == "deep":
        from .collect import coverage_gaps, source_quality
        quality = source_quality(pool, query.as_of)
        quality["remaining_gaps"] = coverage_gaps(pool, query)
        notify("quality_gate", "正在检查深度报告最低资料门槛", **quality)
        if not quality["met"] and not allow_partial:
            raise ValueError("深度报告资料不足：至少需要 5 篇有效文档、3 个独立发布方和 "
                             "2 篇官方或监管资料；请扩大日期窗口或补充资料后重试")
    notify("encoder", "正在加载本地语义检索模型" if not demo else "正在加载离线演示检索器")
    encoder = encoder or (HashEncoder() if demo else MiniLMEncoder())
    chunks = []
    notify("chunk", "正在切分原文并建立可追溯证据片段", source_count=len(pool))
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
            provider = HostedProvider.from_env(max_tokens=6000) if query.report_depth == "deep" else HostedProvider.from_env()
    preparation_seconds = time.perf_counter() - preparation_started
    stage_timeout = getattr(getattr(provider, "config", None), "timeout", 90)
    # Synchronous CPU preparation cannot be force-cancelled. Account for it before
    # starting hosted requests, and retain a structured timeout result if exhausted.
    remaining = max(0.000001, total_timeout_seconds - preparation_seconds)
    pipeline = Pipeline(retriever, provider, timeout_seconds=stage_timeout,
                        total_timeout_seconds=remaining, progress=progress)
    record = await pipeline.run(query, variant=variant, dataset_kind=dataset_kind,
                                source_snapshots={s.id: s.snapshot_hash for s in pool})
    if issuer_rejected:
        record.timings["issuer_rejected_count"] = issuer_rejected
    if financial_data and dataset_kind == "real":
        if financial_data.get("symbol") != query.company or financial_data.get("as_of") != str(query.as_of):
            raise ValueError("Financial snapshot must match the research company and cutoff")
        record.financials = financial_data
    if quality is not None:
        record.timings["source_quality"] = quality
        if memory_priority:
            record.timings["memory_priority"] = memory_priority
        if collection_audit and collection_audit.get("query_id") == query.id:
            record.timings["supplemental_searches"] = [
                event["topics"] for event in collection_audit.get("events", [])
                if event.get("event") == "search_expand"
            ]
            record.timings["search_plan"] = [
                event["topics"] for event in collection_audit.get("events", [])
                if event.get("event") == "search_plan"
            ]
        if not quality["met"] and record.brief:
            record.brief.limitations.insert(0, "资料覆盖不足：本报告为有限资料初稿。有效文档 "
                f"{quality['documents']}/5、发布方 {quality['publishers']}/3、官方资料 {quality['official']}/2。")
    record.timings["preparation_seconds"] = round(preparation_seconds, 4)
    record.timings["retrieval"] = getattr(retriever, "events", [])
    record.timings["pipeline_seconds"] = record.timings["total_seconds"]
    record.timings["total_seconds"] = round(time.perf_counter() - preparation_started, 4)
    target = root / "runs" / record.id
    target.mkdir(parents=True, exist_ok=True)
    (target / "run.json").write_text(record.model_dump_json(indent=2), encoding="utf-8")
    (target / "chunks.json").write_text(json.dumps([c.model_dump(mode="json") for c in chunks], indent=2), encoding="utf-8")
    (target / "sources.json").write_text(json.dumps(
        [source.model_dump(mode="json") for source in pool], ensure_ascii=False, indent=2), encoding="utf-8")
    (target / "brief.md").write_text(render_brief(record, chunks), encoding="utf-8")
    store.save_run(record.model_dump(mode="json"))
    notify("saved", "研究结果、原文证据和运行记录已保存", output=str(target))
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
    source_rows = json.loads(source_path.read_text(encoding="utf-8")) if source_path.exists() else []
    sources = [Source.model_validate(row) for row in source_rows]
    snapshot_hashes = {source.id: _stored_snapshot_hash(row, source)
                       for row, source in zip(source_rows, sources, strict=True)}
    if (len(sources) != len(snapshot_hashes) or
            record.source_snapshots and snapshot_hashes != record.source_snapshots):
        raise ValueError("Saved source snapshots do not match this run")
    mapping = {s.id: s for s in sources}
    chunk_ids = {c.id for c in chunks}
    referenced = set(record.selected_ids) | set(record.initial_selected_ids)
    if record.brief:
        referenced.update(cid for f in record.brief.findings for cid in f.evidence_ids)
    if len(chunk_ids) != len(chunks) or not referenced.issubset(chunk_ids):
        raise ValueError("Saved run references missing or duplicate evidence")
    if mapping and any(c.source_id not in mapping or not valid_chunk_offsets(c, mapping[c.source_id])
                       or any(getattr(c, key) != getattr(mapping[c.source_id], key)
                              for key in ("company", "url", "title", "published_at")) for c in chunks):
        raise ValueError("Saved chunks do not match this run's original sources")
    return record, chunks, sources, str(target)


def _stored_snapshot_hash(row, source):
    legacy_fields = {"id", "company", "url", "title", "text", "published_at", "retrieved_at", "content_hash"}
    if row.keys() == legacy_fields:
        identity = {key: row[key] for key in sorted(legacy_fields - {"retrieved_at", "id"})}
        return hashlib.sha256(json.dumps(identity, ensure_ascii=False).encode()).hexdigest()
    return source.snapshot_hash
