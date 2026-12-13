"""Parse PDFs with PyMuPDF, chunk by section keeping tables whole, and index in Chroma + BM25."""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
import tiktoken

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import get_config  # noqa: E402
from app.rag.embeddings import get_embedder  # noqa: E402

_ENCODING = None
_ENCODING_FAILED = False


def _get_encoding():
    global _ENCODING, _ENCODING_FAILED
    if _ENCODING is None and not _ENCODING_FAILED:
        try:
            _ENCODING = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODING_FAILED = True
    return _ENCODING


_SECTION_RE = re.compile(r"^(\d+\.\s+[A-Z][^\n]{2,90})$")
_DOC_TYPE_RE = re.compile(r"Document Type:\s*([^|\n]+)", re.IGNORECASE)
_EFF_DATE_RE = re.compile(r"Effective Date:\s*(\d{4}-\d{2}-\d{2})", re.IGNORECASE)


def count_tokens(text: str) -> int:
    enc = _get_encoding()
    if enc is not None:
        return len(enc.encode(text))
    return max(1, int(len(text.split()) * 1.35))


def _table_to_markdown(rows: list[list[Any]]) -> str:
    cleaned: list[list[str]] = []
    for row in rows:
        cleaned.append([str(cell or "").replace("\n", " ").strip() for cell in row])
    if not cleaned:
        return ""
    ncols = max(len(r) for r in cleaned)
    norm = [r + [""] * (ncols - len(r)) for r in cleaned]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * ncols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep, *body])


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


def _infer_doc_metadata(first_page_text: str, filename: str) -> tuple[str, str]:
    doc_type = ""
    eff_date = ""
    m_dt = _DOC_TYPE_RE.search(first_page_text)
    if m_dt:
        doc_type = m_dt.group(1).strip()
    m_ed = _EFF_DATE_RE.search(first_page_text)
    if m_ed:
        eff_date = m_ed.group(1).strip()

    if not doc_type:
        low = filename.lower()
        if "factsheet" in low:
            doc_type = "Fund Factsheet"
        elif "outlook" in low:
            doc_type = "Market Outlook"
        elif "fee" in low:
            doc_type = "Fee Schedule"
        elif "policy" in low:
            doc_type = "Compliance Policy"
        elif "guide" in low:
            doc_type = "Product Guide"
        else:
            doc_type = "Document"
    return doc_type, eff_date


def _extract_page_items(page: pymupdf.Page) -> list[dict[str, Any]]:
    """Extract ordered prose blocks and whole Markdown tables on a single PDF page."""
    tables = page.find_tables()
    table_items: list[dict[str, Any]] = []
    table_bboxes: list[tuple[float, float, float, float]] = []

    for tbl in tables.tables:
        bbox = tuple(tbl.bbox)
        table_bboxes.append(bbox)
        md = _table_to_markdown(tbl.extract())
        if md.strip():
            table_items.append({"y0": bbox[1], "kind": "table", "text": md})

    prose_items: list[dict[str, Any]] = []
    blocks = page.get_text("blocks")
    for blk in blocks:
        x0, y0, x1, y1, text, _, block_type = blk
        if block_type != 0:
            continue
        clean = text.strip()
        if not clean:
            continue
        # Skip footer lines
        if clean.startswith("Meridian Wealth Management |") or re.fullmatch(r"Page \d+", clean):
            continue
        if any(_bbox_overlaps((x0, y0, x1, y1), tb) for tb in table_bboxes):
            continue
        prose_items.append({"y0": y0, "kind": "prose", "text": clean})

    items = sorted(prose_items + table_items, key=lambda it: it["y0"])
    return items


def _split_text_with_overlap(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    enc = _get_encoding()
    if enc is not None:
        tokens = enc.encode(text)
        if len(tokens) <= max_tokens:
            return [text]
        chunks: list[str] = []
        step = max(1, max_tokens - overlap_tokens)
        start = 0
        while start < len(tokens):
            end = min(len(tokens), start + max_tokens)
            chunks.append(enc.decode(tokens[start:end]).strip())
            if end >= len(tokens):
                break
            start += step
        return chunks

    words = text.split()
    max_words = max(1, int(max_tokens / 1.35))
    overlap_words = max(0, int(overlap_tokens / 1.35))
    if len(words) <= max_words:
        return [text]
    chunks = []
    step = max(1, max_words - overlap_words)
    start = 0
    while start < len(words):
        end = min(len(words), start + max_words)
        chunks.append(" ".join(words[start:end]).strip())
        if end >= len(words):
            break
        start += step
    return chunks


def parse_and_chunk_pdf(
    pdf_path: Path,
    chunk_size_tokens: int = 512,
    chunk_overlap_tokens: int = 64,
) -> list[dict[str, Any]]:
    doc = pymupdf.open(str(pdf_path))
    if len(doc) == 0:
        return []

    first_text = doc[0].get_text("text")
    doc_type, eff_date = _infer_doc_metadata(first_text, pdf_path.name)

    chunks: list[dict[str, Any]] = []
    current_section = "Overview"

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        items = _extract_page_items(doc[page_idx])

        # Group items by section on this page; keep tables atomic
        section_segments: list[tuple[str, str, bool]] = []  # (section, content, is_table)
        for item in items:
            if item["kind"] == "table":
                section_segments.append((current_section, item["text"], True))
            else:
                lines = [ln.strip() for ln in item["text"].splitlines() if ln.strip()]
                if len(lines) == 1 and _SECTION_RE.match(lines[0]):
                    current_section = lines[0]
                    section_segments.append((current_section, lines[0], False))
                else:
                    for ln in lines:
                        if _SECTION_RE.match(ln):
                            current_section = ln
                    section_segments.append((current_section, item["text"], False))

        # Pack segments into chunks respecting section boundaries & keeping tables whole
        buf_text = ""
        buf_section = current_section

        def _flush_buf() -> None:
            nonlocal buf_text
            txt = buf_text.strip()
            if not txt:
                return
            for sub_txt in _split_text_with_overlap(txt, chunk_size_tokens, chunk_overlap_tokens):
                chunks.append(
                    {
                        "text": sub_txt,
                        "source_file": pdf_path.name,
                        "page": page_num,
                        "doc_type": doc_type,
                        "section": buf_section,
                        "effective_date": eff_date,
                    }
                )
            buf_text = ""

        for sec, content, is_table in section_segments:
            if sec != buf_section and buf_text.strip():
                _flush_buf()
            buf_section = sec

            if is_table:
                candidate = (buf_text + "\n\n" + content).strip() if buf_text else content
                if count_tokens(candidate) <= chunk_size_tokens:
                    buf_text = candidate
                else:
                    # Flush existing prose, then emit the table whole in its own chunk
                    _flush_buf()
                    buf_section = sec
                    chunks.append(
                        {
                            "text": f"[{sec}]\n{content}",
                            "source_file": pdf_path.name,
                            "page": page_num,
                            "doc_type": doc_type,
                            "section": sec,
                            "effective_date": eff_date,
                        }
                    )
            else:
                candidate = (buf_text + "\n" + content).strip() if buf_text else content
                if count_tokens(candidate) <= chunk_size_tokens:
                    buf_text = candidate
                else:
                    _flush_buf()
                    buf_section = sec
                    buf_text = content

        _flush_buf()

    doc.close()

    # Assign deterministic hash-based IDs (idempotent across re-runs)
    for idx, ch in enumerate(chunks):
        raw_key = f"{ch['source_file']}|{ch['page']}|{ch['section']}|{idx}|{ch['text']}"
        ch["chunk_id"] = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:24]

    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.%-][a-z0-9]+)*", text.lower())


def ingest_all_pdfs(force_recreate_on_embedder_change: bool = True) -> dict[str, Any]:
    cfg = get_config()
    pdfs_dir = cfg.paths.resolve(cfg.paths.pdfs_dir)
    chroma_dir = cfg.paths.resolve(cfg.paths.chroma_dir)
    bm25_path = cfg.paths.resolve(cfg.paths.bm25_path)

    pdf_files = sorted(pdfs_dir.glob("*.pdf"))
    all_chunks: list[dict[str, Any]] = []
    for pdf in pdf_files:
        all_chunks.extend(
            parse_and_chunk_pdf(
                pdf,
                chunk_size_tokens=cfg.rag.chunk_size_tokens,
                chunk_overlap_tokens=cfg.rag.chunk_overlap_tokens,
            )
        )

    embedder = get_embedder()
    chroma_dir.mkdir(parents=True, exist_ok=True)
    sig_file = chroma_dir / "embedder_signature.json"

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection_name = cfg.rag.collection_name

    if force_recreate_on_embedder_change and sig_file.exists():
        prev_sig = json.loads(sig_file.read_text(encoding="utf-8")).get("signature")
        if prev_sig != embedder.signature:
            try:
                client.delete_collection(collection_name)
            except Exception:
                pass

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    sig_file.write_text(json.dumps({"signature": embedder.signature}), encoding="utf-8")

    ids = [c["chunk_id"] for c in all_chunks]
    texts = [c["text"] for c in all_chunks]
    metadatas = [
        {
            "source_file": c["source_file"],
            "page": int(c["page"]),
            "doc_type": c["doc_type"],
            "section": c["section"],
            "effective_date": c["effective_date"],
        }
        for c in all_chunks
    ]

    embeddings = embedder.embed_documents(texts)
    collection.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)

    # Remove any stale IDs not in current PDF set so re-ingestion stays clean & idempotent
    existing_ids = set(collection.get(include=[])["ids"])
    stale_ids = list(existing_ids - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    # Persist BM25 index over the exact same chunks
    from rank_bm25 import BM25Okapi

    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": all_chunks}, f)

    return {
        "pdf_count": len(pdf_files),
        "chunk_count": len(all_chunks),
        "chroma_count": collection.count(),
        "embedder": embedder.signature,
    }


def main() -> None:
    stats = ingest_all_pdfs()
    print("PDF ingestion complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
