"""
toll_app/search_engine.py

Search engine for toll charges:

- Loads normalized charges from SQLite.
- Builds sentence embeddings (using the same USE embedder as the news app).
- Builds a FAISS index for fast similarity search.
- Provides a function to run semantic search + optional LLM answer.
"""

from typing import List, Dict, Any, Tuple, Optional

import sqlite3
import numpy as np

from .config import DB_PATH
from .db import get_connection
from semantic_search.embedder import SentenceEmbedder
from semantic_search.indexer import build_faiss_index, search_index
from semantic_search.llm_client import answer_with_llm  # strict RAG LLM helper
from semantic_search.preprocess import preprocess_corpus

# Global objects that we keep in memory for the Gradio app.
_embedder: Optional[SentenceEmbedder] = None
_index = None
_doc_embeddings: Optional[np.ndarray] = None
_charges: List[Dict[str, Any]] = []
_doc_ids: List[int] = []  # Mapping from FAISS index position -> charges.id


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def load_all_charges() -> List[Dict[str, Any]]:
    """
    Load all rows from the `charges` table as a list of dicts.
    """
    conn: sqlite3.Connection = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT
                id,
                posted_datetime,
                entry_datetime,
                exit_datetime,
                transaction_id,
                location,
                tolltag_id,
                plate,
                transaction_type,
                description,
                amount,
                balance_before,
                balance_after,
                source_file,
                raw_text
            FROM charges
            ORDER BY posted_datetime, id;
            """
        )
        rows = cur.fetchall()
        cols = [d[0] for d in cur.description]

        result: List[Dict[str, Any]] = []
        for row in rows:
            result.append({col: val for col, val in zip(cols, row)})

        return result
    finally:
        conn.close()


def _make_doc_text(charge: Dict[str, Any]) -> str:
    """
    Build the text representation of one charge row to embed.

    Option B: We include the full raw_text plus key fields so the model
    has maximal context.

    Example shape:

      "[ID 12][Plate ABC123][TollTag 98765] 2025-12-01T22:34:16 | Location: GBT NB | Type: Toll Charge | Amount: -5.10 | RAW: <raw_text>"
    """
    cid = charge.get("id")
    plate = charge.get("plate") or ""
    tag = charge.get("tolltag_id") or ""
    posted = charge.get("posted_datetime") or ""
    location = charge.get("location") or ""
    ttype = charge.get("transaction_type") or ""
    desc = charge.get("description") or ""
    amount = charge.get("amount")
    amount_str = f"{amount:.2f}" if isinstance(amount, (int, float)) else str(amount)

    raw = charge.get("raw_text") or ""

    return (
        f"[ID {cid}][Plate {plate}][TollTag {tag}] "
        f"{posted} | Location: {location} | Type: {ttype} | "
        f"Description: {desc} | Amount: {amount_str} | RAW: {raw}"
    )


# ---------------------------------------------------------------------------
# Index building
# ---------------------------------------------------------------------------

def rebuild_index() -> str:
    """
    Load all charges from DB and rebuild the in-memory embedding + FAISS index.

    Returns a message describing what happened (for display in UI).
    """
    global _embedder, _index, _doc_embeddings, _charges, _doc_ids

    _charges = load_all_charges()
    if not _charges:
        _index = None
        _doc_embeddings = None
        _doc_ids = []
        return "[INFO] No charges found in database yet."

    # Create or reuse the sentence embedder
    if _embedder is None:
        _embedder = SentenceEmbedder()

    # Build the text corpus from charges
    texts: List[str] = []
    _doc_ids = []
    for ch in _charges:
        texts.append(_make_doc_text(ch))
        _doc_ids.append(int(ch["id"]))

    # Preprocess texts (lowercasing, cleaning, etc.) using the same pipeline
    clean_texts = preprocess_corpus(texts)

    # Compute embeddings in batches with USE
    _doc_embeddings = _embedder.encode(clean_texts)

    # Build FAISS index
    _index = build_faiss_index(_doc_embeddings)

    return f"[INFO] Index built with {len(_charges)} toll charges."


# ---------------------------------------------------------------------------
# Semantic + RAG query
# ---------------------------------------------------------------------------

def query_tolls(query: str, top_k: int = 5) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Run a semantic + (optional) LLM answer over the toll charges.

    Returns:
        (answer_text, top_results)

        - answer_text: a markdown string for display
        - top_results: list of the top-k charge rows (dicts) from the DB
    """
    global _embedder, _index, _doc_embeddings, _charges, _doc_ids

    if _index is None or _doc_embeddings is None or not _charges:
        return "[WARN] No index built yet. Ingest files first.", []

    if not query.strip():
        return "[WARN] Please enter a non-empty query.", []

    if _embedder is None:
        _embedder = SentenceEmbedder()

    # Preprocess and embed the query
    clean_query = preprocess_corpus([query])[0]
    q_emb = _embedder.encode([clean_query])

    # Search FAISS
    distances, indices = search_index(
        index=_index,
        doc_embeddings=_doc_embeddings,
        query_embedding=q_emb,
        top_k=min(top_k, len(_charges)),
    )

    # Collect the matching charges
    results: List[Dict[str, Any]] = []
    docs_for_llm: List[str] = []

    for idx in indices[0]:
        idx_int = int(idx)
        charge = _charges[idx_int]
        results.append(charge)
        docs_for_llm.append(_make_doc_text(charge))

    # Call LLM (strict RAG) – answer based ONLY on these docs
    llm_answer = answer_with_llm(query, docs_for_llm)

    # Build a nice markdown string
    lines: List[str] = []

    if llm_answer:
        lines.append("### AI Summary (based on retrieved toll records)\n")
        lines.append(llm_answer)
        lines.append("\n---\n")
        lines.append("### Top matching toll charges\n")
    else:
        lines.append("### Top matching toll charges (LLM not available)\n")

    for ch in results:
        cid = ch.get("id")
        plate = ch.get("plate") or ""
        tag = ch.get("tolltag_id") or ""
        posted = ch.get("posted_datetime") or ""
        location = ch.get("location") or ""
        desc = ch.get("description") or ""
        amount = ch.get("amount")
        amt_str = f"${amount:.2f}" if isinstance(amount, (int, float)) else str(amount)

        lines.append(
            f"- **ID {cid}** | Plate: `{plate}` | TollTag: `{tag}` | "
            f"Posted: {posted} | Location: {location} | Amount: {amt_str}\n"
            f"  - {desc}"
        )

    answer_text = "\n".join(lines)
    return answer_text, results
                