"""Hybrid RAG retriever: Vector (Chroma) + BM25 -> RRF -> Cross-Encoder Re-rank."""

from __future__ import annotations

import os
import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import chromadb

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_config  # noqa: E402
from app.models import DocChunk  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402
from scripts.ingest_pdfs import tokenize_for_bm25  # noqa: E402


@lru_cache(maxsize=1)
def _get_reranker():
    cfg = get_config()
    from sentence_transformers import CrossEncoder

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return CrossEncoder(cfg.rag.reranker_model, local_files_only=True)
    except Exception:
        os.environ.pop("HF_HUB_OFFLINE", None)
        return CrossEncoder(cfg.rag.reranker_model)


def _matches_filters(meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True
    for key, val in filters.items():
        if val is None or val == "":
            continue
        if str(meta.get(key, "")).lower() != str(val).lower():
            return False
    return True


def _build_chroma_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    active = {k: v for k, v in filters.items() if v is not None and v != ""}
    if not active:
        return None
    if len(active) == 1:
        k, v = next(iter(active.items()))
        return {k: v}
    return {"$and": [{k: v} for k, v in active.items()]}


def hybrid_search(
    query: str,
    k: int | None = None,
    filters: dict[str, Any] | None = None,
) -> list[DocChunk]:
    """
    Hybrid retrieval pipeline:
      1. Vector top-k from Chroma + BM25 top-k
      2. Reciprocal Rank Fusion (RRF)
      3. Cross-encoder re-rank -> keep top_k above min_rerank_score
    """
    cfg = get_config()
    candidate_k = k or cfg.rag.candidate_k
    rrf_k = cfg.rag.rrf_k

    chroma_dir = cfg.paths.resolve(cfg.paths.chroma_dir)
    bm25_path = cfg.paths.resolve(cfg.paths.bm25_path)

    if not chroma_dir.exists() or not bm25_path.exists():
        raise FileNotFoundError(
            "RAG indexes not found. Run `python scripts/ingest_pdfs.py` first."
        )

    # 1a. Vector search
    embedder = get_embedder()
    q_vec = embedder.embed_query(query)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_collection(cfg.rag.collection_name)

    where = _build_chroma_where(filters)
    total_docs = max(1, collection.count())
    vec_res = collection.query(
        query_embeddings=[q_vec],
        n_results=min(candidate_k, total_docs),
        where=where,
        include=["documents", "metadatas"],
    )

    candidates: dict[str, dict[str, Any]] = {}
    vec_ids = vec_res.get("ids", [[]])[0]
    vec_docs = vec_res.get("documents", [[]])[0]
    vec_metas = vec_res.get("metadatas", [[]])[0]

    for rank, (cid, doc_txt, meta) in enumerate(zip(vec_ids, vec_docs, vec_metas), start=1):
        candidates[cid] = {
            "chunk_id": cid,
            "text": doc_txt,
            "source_file": meta.get("source_file", ""),
            "page": int(meta.get("page", 1)),
            "doc_type": meta.get("doc_type", ""),
            "section": meta.get("section", ""),
            "effective_date": meta.get("effective_date", ""),
            "vector_rank": rank,
            "bm25_rank": None,
            "rrf_score": 1.0 / (rrf_k + rank),
        }

    # 1b. BM25 search
    with open(bm25_path, "rb") as f:
        bm25_data = pickle.load(f)
    bm25 = bm25_data["bm25"]
    chunks = bm25_data["chunks"]

    scores = bm25.get_scores(tokenize_for_bm25(query))
    ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)

    bm25_rank = 0
    for idx in ranked_indices:
        ch = chunks[idx]
        if not _matches_filters(ch, filters):
            continue
        if scores[idx] <= 0 and bm25_rank >= 5:
            break
        bm25_rank += 1
        cid = ch["chunk_id"]
        if cid in candidates:
            candidates[cid]["bm25_rank"] = bm25_rank
            candidates[cid]["rrf_score"] += 1.0 / (rrf_k + bm25_rank)
        else:
            candidates[cid] = {
                "chunk_id": cid,
                "text": ch["text"],
                "source_file": ch["source_file"],
                "page": int(ch["page"]),
                "doc_type": ch.get("doc_type", ""),
                "section": ch.get("section", ""),
                "effective_date": ch.get("effective_date", ""),
                "vector_rank": None,
                "bm25_rank": bm25_rank,
                "rrf_score": 1.0 / (rrf_k + bm25_rank),
            }
        if bm25_rank >= candidate_k:
            break

    if not candidates:
        return []

    # 2. Sort by RRF score and re-rank with CrossEncoder
    rrf_sorted = sorted(candidates.values(), key=lambda c: c["rrf_score"], reverse=True)
    rerank_pool = rrf_sorted[: max(candidate_k, cfg.rag.top_k * 3)]

    reranker = _get_reranker()
    pairs = [(query, c["text"]) for c in rerank_pool]
    rerank_scores = reranker.predict(pairs)

    results: list[DocChunk] = []
    for c, r_score in zip(rerank_pool, rerank_scores):
        score_f = float(r_score)
        if score_f < cfg.rag.min_rerank_score:
            continue
        results.append(
            DocChunk(
                chunk_id=c["chunk_id"],
                text=c["text"],
                source_file=c["source_file"],
                page=c["page"],
                doc_type=c["doc_type"],
                section=c["section"],
                effective_date=c["effective_date"],
                vector_rank=c["vector_rank"],
                bm25_rank=c["bm25_rank"],
                rrf_score=round(c["rrf_score"], 6),
                rerank_score=round(score_f, 4),
            )
        )

    results.sort(key=lambda ch: ch.rerank_score, reverse=True)
    return results[: cfg.rag.top_k]


def main() -> None:
    query = " ".join(sys.argv[1:]).strip() or "What is the expense ratio of the Meridian Growth Fund?"
    print(f"Query: {query}\n")
    hits = hybrid_search(query)
    if not hits:
        print("No chunks passed threshold.")
        return
    for i, ch in enumerate(hits, start=1):
        print(
            f"[{i}] {ch.source_file} (p.{ch.page}) | {ch.section} | "
            f"vec={ch.vector_rank} bm25={ch.bm25_rank} rrf={ch.rrf_score:.4f} rerank={ch.rerank_score:.3f}"
        )
        print(f"    {ch.text[:220].replace(chr(10), ' ')}...\n")


if __name__ == "__main__":
    main()
