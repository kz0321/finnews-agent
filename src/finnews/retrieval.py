"""Bounded, dated lexical/dense passage retrieval with original character offsets.

HashEncoder is an explicitly synthetic offline test substitute, not semantic retrieval.
MiniLMEncoder is the actual CPU semantic retriever used by non-demo runs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter, OrderedDict
from datetime import date, timedelta
from pathlib import Path
from threading import Lock

import numpy as np
from rank_bm25 import BM25Okapi

from .models import Chunk
from .tables import core_metric, financial_table_rows

TOKEN_PATTERN = re.compile(r"[$€£]?\d[\d,]*(?:\.\d+)?%?|[A-Za-z][A-Za-z0-9]*(?:[-'][A-Za-z0-9]+)*|[^\w\s]", re.UNICODE)
CHUNK_VERSION = "sentence-offset-v1"
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

MAX_EVIDENCE_CHUNKS = 8
DEFAULT_MAX_CHUNKS_PER_SOURCE = 3
SMALL_POOL_MAX_CHUNKS_PER_SOURCE = 8
EVIDENCE_CONTEXT_BUDGET = 8000
CL100K_CONTEXT_BUDGET = 2000
_VECTOR_MEMORY_CACHE_LIMIT = 2048
_VECTOR_MEMORY_CACHE = OrderedDict()
_VECTOR_MEMORY_CACHE_LOCK = Lock()


def _cached_vector(key):
    with _VECTOR_MEMORY_CACHE_LOCK:
        vector = _VECTOR_MEMORY_CACHE.get(key)
        if vector is not None:
            _VECTOR_MEMORY_CACHE.move_to_end(key)
        return vector


def _remember_vector(key, vector):
    value = np.asarray(vector, dtype=np.float32).copy()
    with _VECTOR_MEMORY_CACHE_LOCK:
        _VECTOR_MEMORY_CACHE[key] = value
        _VECTOR_MEMORY_CACHE.move_to_end(key)
        while len(_VECTOR_MEMORY_CACHE) > _VECTOR_MEMORY_CACHE_LIMIT:
            _VECTOR_MEMORY_CACHE.popitem(last=False)


def financial_tokens(text):
    """Preserve financial amounts/percentages and currency symbols in lexical search."""
    return [m.group().lower().replace(",", "") if any(c.isdigit() for c in m.group())
            else m.group().lower() for m in TOKEN_PATTERN.finditer(text)]


def industry_measurements(text, company):
    """Return verbatim sentences containing a company, period and market measure."""
    name = re.compile(r"(?<!\w)" + re.escape(company) + r"(?!\w)", re.I)
    measurement = re.compile(r"shipments?|market share|sell[- ](in|through)|出货|份额", re.I)
    value = re.compile(r"\d[\d.,]*\s*(?:%|million|thousand|万台|亿台)", re.I)
    period = re.compile(r"\b20\d\d\b|\b[1-4]Q\d\d\b")
    sentences = re.split(r"(?<=[.!?。！？])\s+|\n+", text)
    for sentence in sentences:
        if (name.search(sentence) and measurement.search(sentence) and value.search(sentence)
                and period.search(sentence)):
            yield sentence.strip()


class RegexTokenizer:
    """Network-free tokenizer for labelled demo fixtures only."""
    def encode(self, text, add_special_tokens=False):
        return financial_tokens(text)

    def __call__(self, text, **kwargs):
        matches = list(TOKEN_PATTERN.finditer(text))
        return {"input_ids": [m.group() for m in matches],
                "offset_mapping": [(m.start(), m.end()) for m in matches]}


class HashEncoder:
    model_id = "demo-hash-v1-384-NOT-SEMANTIC"
    tokenizer = RegexTokenizer()

    def encode(self, texts):
        matrix = np.zeros((len(texts), 384), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in financial_tokens(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % matrix.shape[1]
                matrix[row, index] += 1.0 if digest[4] & 1 else -1.0
        return _normalize(matrix)


class MiniLMEncoder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2", revision=None):
        from sentence_transformers import SentenceTransformer
        revision = revision or os.getenv("FINNEWS_EMBEDDING_REVISION") or MINILM_REVISION
        self.model = SentenceTransformer(model_name, device="cpu", revision=revision)
        self.model.max_seq_length = 256
        self.tokenizer = self.model.tokenizer
        config = self.model[0].auto_model.config
        resolved_revision = getattr(config, "_commit_hash", None) or revision or "local-unversioned"
        self.model_id = f"{model_name}@{resolved_revision}:max256:normalized:cpu"

    def encode(self, texts):
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        for text in texts:
            if len(self.tokenizer.encode(text, add_special_tokens=True)) > 256:
                raise ValueError("Encoder input exceeds 256 tokens; silent truncation is forbidden")
        return np.asarray(self.model.encode(texts, normalize_embeddings=True,
                          convert_to_numpy=True, show_progress_bar=False), dtype=np.float32)


def _normalize(matrix):
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _token_length(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False))


def _token_offsets(tokenizer, text):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        backend = copy.deepcopy(backend)
        backend.no_truncation()
        return backend.encode(text, add_special_tokens=False).offsets
    return tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]


def _short_title(title, tokenizer, budget=48):
    offsets = tokenizer(title, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) <= budget:
        return title
    return title[:offsets[budget - 1][1]]


def encoder_text(chunk, tokenizer):
    if chunk.table_header:
        header = _short_title(chunk.table_header.text, tokenizer, budget=60)
        return header + "\n" + chunk.text
    return _short_title(chunk.title, tokenizer) + "\n" + chunk.text


def build_chunks(source, tokenizer=None):
    """Split near sentence ends with <=180 tokens and up to 24 tokens of overlap.

    Offsets index the saved source text verbatim. No strip/normalization occurs here.
    The caller must use the same tokenizer as the intended encoder.
    """
    tokenizer = tokenizer or RegexTokenizer()
    offsets = _token_offsets(tokenizer, source.text)
    offsets = [(int(a), int(b)) for a, b in offsets if b > a]
    if not offsets:
        return []
    boundaries = {m.end() for m in re.finditer(r"[.!?](?=\s|$)|\n", source.text)}
    result, first = [], 0
    while first < len(offsets):
        last = min(first + 180, len(offsets))
        if last < len(offsets):
            candidates = [i for i in range(first + 90, last + 1) if offsets[i - 1][1] in boundaries]
            if candidates:
                last = candidates[-1]
        start, end = offsets[first][0], offsets[last - 1][1]
        # Some tokenizers add context-sensitive tokens on re-encoding a substring.
        # Keep shrinking, rather than silently truncating or inventing offsets.
        title = _short_title(source.title, tokenizer)
        while last > first + 1 and (_token_length(tokenizer, source.text[start:end]) > 180 or
                len(tokenizer.encode(title + "\n" + source.text[start:end], add_special_tokens=True)) > 256):
            last -= 1
            end = offsets[last - 1][1]
        text = source.text[start:end]
        if _token_length(tokenizer, text) > 180:
            raise ValueError("A source token cannot fit in the chunk budget")
        identity = f"{CHUNK_VERSION}:{source.id}:{source.content_hash}:{start}:{end}"
        result.append(Chunk(id="c_" + hashlib.sha256(identity.encode()).hexdigest()[:20],
            source_id=source.id, company=source.company, text=text, title=source.title,
            url=source.url, start=start, end=end, published_at=source.published_at,
            date_status=source.date_status, source_tier=source.source_tier,
            source_kind=source.source_kind, publisher=source.publisher,
            token_count=_token_length(tokenizer, text)))
        if last == len(offsets):
            break
        first = max(first + 1, last - 24)
    if source.source_kind in {"official", "regulator"}:
        for header, start, end in financial_table_rows(source.text):
            row = source.text[start:end]
            count = _token_length(tokenizer, row)
            if not 0 < count <= 180 or _token_length(tokenizer, header.text) > 150:
                continue
            identity = f"financial-table-v1:{source.id}:{source.content_hash}:{header.start}:{header.end}:{start}:{end}"
            result.append(Chunk(id="c_" + hashlib.sha256(identity.encode()).hexdigest()[:20],
                source_id=source.id, company=source.company, url=source.url, title=source.title,
                text=row, start=start, end=end, published_at=source.published_at, publisher=source.publisher,
                date_status=source.date_status, source_tier=source.source_tier, source_kind=source.source_kind,
                token_count=count, table_header=header))
    return result


def render_context(chunks):
    """Single shared evidence representation used for both budgeting and model input."""
    return json.dumps([{
        "id": c.id, "source_id": c.source_id, "title": c.title, "url": c.url,
        "published_at": str(c.published_at) if c.published_at else None,
        "date_status": c.date_status, "source_tier": c.source_tier,
        "source_kind": c.source_kind, "publisher": c.publisher,
        "background": c.background, "start": c.start, "end": c.end, "text": c.text,
        **({"table_header": c.table_header.model_dump()} if c.table_header else {}),
    } for c in chunks], ensure_ascii=False, separators=(",", ":"))


_ENCODING = None


def context_token_count(context):
    """Count cl100k tokens when explicitly enabled, otherwise conservative UTF-8 bytes.

    Byte count is a safe upper bound for byte-pair tokenizers and needs no download.
    Set FINNEWS_TOKEN_COUNTER=cl100k to enable tiktoken (first use caches its asset).
    cl100k is a documented proxy, not the exact tokenizer of every hosted provider.
    """
    global _ENCODING
    if os.getenv("FINNEWS_TOKEN_COUNTER", "bytes") == "cl100k":
        import tiktoken
        if _ENCODING is None:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
        return len(_ENCODING.encode(context, disallowed_special=()))
    return len(context.encode("utf-8"))


def _too_overlapping(chunk, selected):
    for other in selected:
        if chunk.source_id != other.source_id:
            continue
        overlap = max(0, min(chunk.end, other.end) - max(chunk.start, other.start))
        if overlap / max(1, min(chunk.end - chunk.start, other.end - other.start)) > 0.5:
            return True
    return False


def select_evidence(ranked_chunks, as_of, window_days, pinned_ids=(), limit=8, token_budget=2000,
                    max_per_source=3, max_background=2, min_sources=1):
    """Greedy shared caps with protected evidence; impossible pins fail explicitly."""
    if isinstance(as_of, str):
        as_of = date.fromisoformat(as_of)
    if (window_days not in {7, 30} or not 0 <= limit <= 24 or token_budget < 0
            or max_per_source < 1 or max_background < 0 or min_sources < 1):
        raise ValueError("Invalid evidence selection limits")
    begin = as_of - timedelta(days=window_days - 1)
    pinned = set(pinned_ids)
    candidates = {}
    for chunk in ranked_chunks:
        if chunk.published_at is not None and chunk.published_at <= as_of:
            candidates.setdefault(chunk.id, chunk.model_copy(update={"background": chunk.published_at < begin}))
    if not pinned.issubset(candidates):
        raise ValueError("Pinned evidence is missing, undated or after the cutoff")
    ordered = [c for c in candidates.values() if c.id in pinned]
    remaining = [c for c in candidates.values() if c.id not in pinned]
    if min_sources > 1:
        first_by_source, rest = [], []
        seen_sources = {c.source_id for c in ordered}
        seen_publishers = {c.publisher for c in ordered if c.publisher}
        # Reserve early slots for different evidence classes and publishers.
        # This prevents a long media article or filing from crowding out the
        # company's own release, a transcript, or an independent source.
        for kind in ("official", "regulator", "transcript", "media", "industry", "other"):
            match = next((chunk for chunk in remaining
                          if chunk.source_kind == kind and chunk.source_id not in seen_sources
                          and (not chunk.publisher or chunk.publisher not in seen_publishers)), None)
            if match is not None and len(seen_sources) < min_sources:
                first_by_source.append(match)
                seen_sources.add(match.source_id)
                if match.publisher:
                    seen_publishers.add(match.publisher)
        for chunk in remaining:
            if chunk.source_id not in seen_sources and len(seen_sources) < min_sources:
                first_by_source.append(chunk)
                seen_sources.add(chunk.source_id)
            else:
                rest.append(chunk)
        remaining = first_by_source + rest
    ordered += remaining
    selected, counts, backgrounds = [], Counter(), 0
    for chunk in ordered:
        allowed = (len(selected) < limit and counts[chunk.source_id] < max_per_source
                   and (not chunk.background or backgrounds < max_background)
                   and not _too_overlapping(chunk, selected)
                   and context_token_count(render_context(selected + [chunk])) <= token_budget)
        if not allowed:
            if chunk.id in pinned:
                raise ValueError("Pinned evidence cannot satisfy common count/diversity/token limits")
            continue
        selected.append(chunk)
        counts[chunk.source_id] += 1
        backgrounds += int(chunk.background)
    return selected


class Retriever:
    def __init__(self, chunks, encoder, cache_dir):
        self.chunks = list(chunks)
        self.encoder = encoder
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._vectors = None
        self.cache_hit = False
        self.cached_vectors = 0
        self.encoded_vectors = 0
        self.events = []

    def _document_vectors(self):
        if self._vectors is not None:
            return self._vectors
        texts = [encoder_text(c, self.encoder.tokenizer) for c in self.chunks]
        vectors, missing, paths = [None] * len(texts), [], []
        for index, text in enumerate(texts):
            fingerprint = json.dumps({"encoder": self.encoder.model_id, "text": text}, ensure_ascii=False)
            cache = self.cache_dir / (hashlib.sha256(fingerprint.encode()).hexdigest() + ".npz")
            paths.append(cache)
            vector = _cached_vector(cache.stem)
            if vector is not None and vector.ndim == 1 and vector.size == 384 and np.isfinite(vector).all():
                vectors[index] = vector
                self.cached_vectors += 1
                continue
            if cache.exists():
                try:
                    with np.load(cache, allow_pickle=False) as data:
                        vector = data["vector"]
                    if vector.ndim == 1 and vector.size == 384 and np.isfinite(vector).all():
                        vectors[index] = vector
                        _remember_vector(cache.stem, vector)
                        self.cached_vectors += 1
                        continue
                except (OSError, ValueError, KeyError):
                    pass
            missing.append(index)
        if missing:
            generated = _normalize(self.encoder.encode([texts[i] for i in missing]))
            self.encoded_vectors += len(missing)
            for index, vector in zip(missing, generated, strict=True):
                vectors[index] = vector
                _remember_vector(paths[index].stem, vector)
                with tempfile.NamedTemporaryFile(dir=self.cache_dir, suffix=".npz", delete=False) as handle:
                    temp_path = Path(handle.name)
                    np.savez_compressed(handle, vector=vector)
                try:
                    os.replace(temp_path, paths[index])
                finally:
                    temp_path.unlink(missing_ok=True)
        self.cache_hit = not missing
        self._vectors = _normalize(np.stack(vectors))
        return self._vectors

    def retrieve(self, query, as_of, window_days, mode="hybrid", pinned_ids=(), exclude_ids=(), limit=8,
                 token_budget=2000, max_per_source=3, max_background=2, min_sources=1, industry_name=None):
        started = time.perf_counter()
        timing = {"mode": mode, "index_seconds": 0.0, "query_embedding_seconds": 0.0}
        if mode not in {"bm25", "hybrid"}:
            raise ValueError("Retrieval mode must be bm25 or hybrid")
        if isinstance(as_of, str):
            as_of = date.fromisoformat(as_of)
        excluded = set(exclude_ids)
        eligible = [i for i, c in enumerate(self.chunks) if c.id not in excluded
                    and c.published_at is not None and c.published_at <= as_of]
        if not eligible:
            if pinned_ids:
                raise ValueError("No eligible pinned evidence")
            timing.update(total_seconds=time.perf_counter() - started, eligible_chunks=0, selected_chunks=0)
            self.events.append(timing)
            return []
        lexical_started = time.perf_counter()
        documents = [financial_tokens(encoder_text(self.chunks[i], self.encoder.tokenizer)) or ["__empty__"]
                     for i in eligible]
        lexical = BM25Okapi(documents).get_scores(financial_tokens(query))
        candidate_k = max(60, limit * 10) if limit > MAX_EVIDENCE_CHUNKS or industry_name else 20
        lexical_rank = sorted(range(len(eligible)),
                              key=lambda j: (-float(lexical[j]), self.chunks[eligible[j]].id))[:candidate_k]
        timing["lexical_seconds"] = time.perf_counter() - lexical_started
        if mode == "bm25":
            ranks = lexical_rank
        else:
            embedding_started = time.perf_counter()
            query_vector = _normalize(self.encoder.encode([query]))[0]
            timing["query_embedding_seconds"] = time.perf_counter() - embedding_started
            index_started = time.perf_counter()
            vectors = self._document_vectors()
            timing["index_seconds"] = time.perf_counter() - index_started
            # Float64 scoring avoids rare Accelerate/float32 overflow warnings
            # observed on Apple Silicon even when both normalized operands are finite.
            left = np.asarray(vectors[eligible], dtype=np.float64)
            right = np.asarray(query_vector, dtype=np.float64)
            scores = np.sum(left * right[None, :], axis=1, dtype=np.float64)
            if not np.isfinite(scores).all():
                raise ValueError("Semantic similarity produced non-finite scores")
            dense_rank = sorted(range(len(eligible)),
                                key=lambda j: (-float(scores[j]), self.chunks[eligible[j]].id))[:candidate_k]
            fused = {}
            for ranked in (lexical_rank, dense_rank):
                for position, j in enumerate(ranked, 1):
                    fused[j] = fused.get(j, 0) + 1 / (60 + position)
            # Equal RRF sums are common in tiny course candidate pools. Dense
            # similarity, then BM25 score, resolve ties before the stable ID.
            ranks = sorted(fused, key=lambda j: (-fused[j], -float(scores[j]),
                           -float(lexical[j]), self.chunks[eligible[j]].id))
        ranked = [self.chunks[eligible[j]] for j in ranks]
        if industry_name:
            matches = []
            for i in eligible:
                chunk = self.chunks[i]
                if chunk.source_kind != "industry":
                    continue
                # Titles and publisher descriptions alone cannot establish an
                # industry fact. Require measurement, company and number in prose.
                if not next(industry_measurements(chunk.text, industry_name), None):
                    continue
                matches.append(chunk)
            score_order = {c.id: i for i, c in enumerate(ranked)}
            matches.sort(key=lambda c: (score_order.get(c.id, len(ranked)), c.start, c.id))
            promoted = {c.id for c in matches}
            ranked = matches + [c for c in ranked if c.id not in promoted]
            timing["industry_measurement_candidates"] = len(matches)
        # Reserve a few high-scoring statement rows, with separate spans for
        # header and row. Preserve the normal source diversity and byte caps.
        begin = as_of - timedelta(days=window_days - 1)
        rank = {chunk.id: i for i, chunk in enumerate(ranked)}
        tables = [self.chunks[i] for i in eligible if self.chunks[i].table_header
                  and self.chunks[i].published_at >= begin]
        tables.sort(key=lambda c: (len(set(re.findall(r"\b20\d{2}\b", c.table_header.text))) < 2,
                                   rank.get(c.id, len(rank)), c.id))
        priority = {}
        for chunk in tables:
            if kind := core_metric(chunk.text):
                priority.setdefault(kind, chunk)
            if len(priority) == 3:
                break
        if priority:
            promoted = {c.id for c in priority.values()}
            ranked = list(priority.values()) + [c for c in ranked if c.id not in promoted]
        # A pin may fall outside either candidate list; keep it available explicitly.
        ranked.extend(c for c in self.chunks if c.id in set(pinned_ids) and c.id not in excluded)
        selection_started = time.perf_counter()
        selected = select_evidence(ranked, as_of, window_days, pinned_ids=pinned_ids, limit=limit,
                                   token_budget=token_budget, max_per_source=max_per_source,
                                   max_background=max_background, min_sources=min_sources)
        timing.update(selection_seconds=time.perf_counter() - selection_started,
                      total_seconds=time.perf_counter() - started, eligible_chunks=len(eligible),
                      selected_chunks=len(selected), cached_vectors=self.cached_vectors,
                      encoded_vectors=self.encoded_vectors)
        timing["selected_table_rows"] = sum(c.table_header is not None for c in selected)
        self.events.append(timing)
        return selected
