"""
indexer.py: index, remove and snapshot single documents for the Admin
"Library" tab. It reuses the building blocks of ingest_pdfs.py, so a document
added on the website is chunked, embedded and stored exactly as the command
line ingestion would do it.

Runs inside the Streamlit container (Qdrant and TEI reached by service name)
or on the host (published ports), like rag_engine.py. Heavy models load on
first use and stay in memory.

Only the library worker thread calls the write functions, one job at a time,
so the shared GPU never sees more than one indexing run.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
import uuid

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ingest_pdfs as ip  # noqa: E402  (needs src/ingestion on sys.path)
import pdf_processing as pp  # noqa: E402
from catalog import CATALOG_COLUMNS, SUPPORTED_LANGS  # noqa: E402,F401

from qdrant_client import QdrantClient  # noqa: E402

# ingest_pdfs turns on INFO logging for the command line; in the app that would
# log every HTTP request, so keep the HTTP client quiet.
logging.getLogger("httpx").setLevel(logging.WARNING)
from qdrant_client.models import FieldCondition, Filter, MatchValue  # noqa: E402

IS_DOCKER = os.environ.get("RUNNING_IN_DOCKER", "false").lower() == "true"
QDRANT_URL = os.environ.get(
    "QDRANT_URL", "http://qdrant-gptforyouth:6333" if IS_DOCKER else ip.QDRANT_URL)
PDF_DIR = os.environ.get("GPT4YOUTH_PDF_DIR") or ip.RAW_PDF_DIR
REMOVED_DIR = os.path.join(PDF_DIR, "removed")
CHILD, PARENT = ip.CHILD_COLLECTION, ip.PARENT_COLLECTION
DOC_FIELDS = ["document_id", "file_name", "title", "summary", "tags", "country", "language",
              "doc_type", "who_it_helps", "how_it_helps", "source_link", "year"]

_lock = threading.Lock()
_models: dict = {}


def document_id(file_name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, file_name))


def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=ip.QDRANT_API_KEY, timeout=300,
                        check_compatibility=False)


def _load_models() -> dict:
    with _lock:
        if not _models:
            from fastembed import SparseTextEmbedding
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ip.EMBED_MODEL_ID)
            sparse = SparseTextEmbedding(model_name=ip.SPARSE_MODEL_ID)
            _models.update(
                tokenizer=tok,
                sparse=sparse,
                child=pp.make_token_splitter(tok, ip.CHILD_TOKENS, ip.CHILD_OVERLAP),
                parent=pp.make_token_splitter(tok, ip.PARENT_TOKENS, ip.PARENT_OVERLAP),
            )
        return _models


def _ensure_collections(qc: QdrantClient) -> None:
    if qc.collection_exists(CHILD) and qc.collection_exists(PARENT):
        return
    dim = len(ip.tei_embed("dimension probe"))
    ip.ensure_child_collection(qc, CHILD, dim, reset=False)
    ip.ensure_parent_collection(qc, PARENT, dim, reset=False)


def pdf_info(path: str) -> dict:
    """Pages, text characters and the PDF's own title, for the upload form."""
    import fitz
    with fitz.open(path) as doc:
        chars = sum(len(p.get_text()) for p in doc)
        return {"pages": doc.page_count, "chars": chars,
                "title": (doc.metadata or {}).get("title") or ""}


def index_file(file_name: str, meta: dict, progress=None) -> dict:
    """(Re)index one PDF from PDF_DIR. Old points of the document are removed
    first, so re-indexing never leaves duplicates. Returns counts."""
    say = progress or (lambda msg: None)
    t0 = time.time()
    path = os.path.join(PDF_DIR, file_name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{file_name} is not in the library folder")
    say("Reading the PDF")
    pages, toc = pp.extract_pages(path)
    if sum(len((p.get("text") or "").strip()) for p in pages) < 200:
        raise ValueError("The PDF has almost no text (is it a scan?). Nothing was indexed.")
    say("Loading the text models")
    m = _load_models()
    meta = {c: meta.get(c, "") for c in CATALOG_COLUMNS} | {"file_name": file_name}

    def sparse_fn(texts):
        return list(m["sparse"].embed(texts))

    say("Splitting and embedding")
    children, parents = ip.build_points_for_doc(
        file_name, pages, toc, meta, m["child"], m["parent"], ip.tei_embed,
        sparse_encode_fn=sparse_fn, tokenizer=m["tokenizer"])
    if not children:
        raise ValueError("No text chunks came out of this PDF. Nothing was indexed.")
    say("Writing to the search index")
    qc = client()
    _ensure_collections(qc)
    doc_id = document_id(file_name)
    ip.delete_doc(qc, CHILD, doc_id)
    ip.delete_doc(qc, PARENT, doc_id)
    ip.upsert_in_batches(qc, PARENT, ip.to_points(parents))
    ip.upsert_in_batches(qc, CHILD, ip.to_points(children))
    return {"pages": len(pages), "parents": len(parents), "chunks": len(children),
            "seconds": round(time.time() - t0, 1)}


def remove_from_index(file_name: str) -> None:
    qc = client()
    doc_id = document_id(file_name)
    for name in (CHILD, PARENT):
        if qc.collection_exists(name):
            ip.delete_doc(qc, name, doc_id)


def _doc_filter(doc_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=doc_id))])


def scan_index() -> list[dict]:
    """One entry per indexed document, with its stored details and counts."""
    qc = client()
    if not qc.collection_exists(CHILD):
        return []
    first = Filter(must=[FieldCondition(key="chunk_index", match=MatchValue(value=0))])
    docs, offset = [], None
    while True:
        points, offset = qc.scroll(CHILD, scroll_filter=first, limit=256, offset=offset,
                                   with_payload=DOC_FIELDS, with_vectors=False)
        docs.extend(p.payload for p in points)
        if offset is None:
            break
    has_parents = qc.collection_exists(PARENT)
    for d in docs:
        f = _doc_filter(d["document_id"])
        d["chunks"] = qc.count(CHILD, count_filter=f, exact=True).count
        d["parents"] = qc.count(PARENT, count_filter=f, exact=True).count if has_parents else 0
    return docs


def index_totals() -> dict:
    qc = client()
    out = {}
    for name in (CHILD, PARENT):
        out[name] = qc.count(name, exact=True).count if qc.collection_exists(name) else 0
    return out


# --- Snapshots ----------------------------------------------------------------
def create_snapshot_pair() -> dict:
    qc = client()
    out = {}
    for name in (CHILD, PARENT):
        d = qc.create_snapshot(name, wait=True)
        out[name] = {"name": d.name, "size": d.size}
    return out


def list_snapshot_names() -> dict:
    qc = client()
    out = {}
    for name in (CHILD, PARENT):
        out[name] = ({d.name: d.size for d in qc.list_snapshots(name)}
                     if qc.collection_exists(name) else {})
    return out


def delete_snapshot_pair(docs_name: str, parents_name: str) -> None:
    qc = client()
    for coll, snap in ((CHILD, docs_name), (PARENT, parents_name)):
        try:
            qc.delete_snapshot(coll, snap, wait=True)
        except Exception as e:  # already gone is fine
            if "not found" not in str(e).lower():
                raise


def restore_snapshot_pair(docs_name: str, parents_name: str) -> None:
    """Replace both collections with the snapshot copies. The snapshot files
    sit in Qdrant's own snapshot folder, so a file:// location works."""
    qc = client()
    for coll, snap in ((CHILD, docs_name), (PARENT, parents_name)):
        qc.recover_snapshot(coll, location=f"file:///qdrant/snapshots/{coll}/{snap}", wait=True)
