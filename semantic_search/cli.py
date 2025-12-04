"""
cli.py

Simple command-line interface (CLI) for our semantic search + optional LLM app.

Flow:
1. Load data (20 Newsgroups).
2. Preprocess text.
3. Create embeddings with Universal Sentence Encoder (batched).
4. Build FAISS index.
5. Repeatedly ask the user for a query:
   - Use FAISS to get top-k semantic matches.
   - Optionally call an LLM to generate an answer based on those docs.
   - Always show the raw retrieved documents.
"""

from typing import List

import numpy as np

from .config import TOP_K
from .data_loader import load_20newsgroups
from .preprocess import preprocess_corpus
from .embedder import SentenceEmbedder
from .indexer import build_faiss_index, search_index
from .llm_client import answer_with_llm  # NEW – optional LLM layer


def run_cli() -> None:
    """
    Entry function for the semantic search command-line app.
    """

    print("=" * 80)
    print(" Semantic Search Demo with USE + FAISS (+ Optional LLM Answering) ")
    print("=" * 80)

    # 1. Load dataset ---------------------------------------------------------
    print("\n[STEP 1/5] Loading 20 Newsgroups dataset...")
    texts, targets, target_names = load_20newsgroups()
    print(f"[INFO] Loaded {len(texts)} documents across {len(target_names)} categories.")

    # 2. Preprocess text ------------------------------------------------------
    print("\n[STEP 2/5] Preprocessing text (cleaning)...")
    clean_texts: List[str] = preprocess_corpus(texts)
    print("[INFO] Sample cleaned text:")
    print(clean_texts[0][:300] + "...")
    # (We only print a short snippet so the screen isn't flooded.)

    # 3. Build embeddings -----------------------------------------------------
    print("\n[STEP 3/5] Building sentence embeddings with Universal Sentence Encoder...")
    embedder = SentenceEmbedder()
    doc_embeddings: np.ndarray = embedder.encode(clean_texts)
    print(f"[INFO] Embeddings shape: {doc_embeddings.shape}")

    # 4. Build FAISS index ----------------------------------------------------
    print("\n[STEP 4/5] Building FAISS index (this enables fast similarity search)...")
    index = build_faiss_index(doc_embeddings)
    print("[INFO] FAISS index is ready.")

    # 5. Interactive search loop ---------------------------------------------
    print("\n[STEP 5/5] Enter queries to search the dataset.")
    print("Type 'quit' or press Enter on an empty line to exit.\n")

    while True:
        # Ask user for a query
        query = input("🔍 Enter your search query: ").strip()

        # Exit condition
        if query.lower() == "quit" or query == "":
            print("\nGoodbye! 👋")
            break

        # Preprocess the query using the same function as the documents
        clean_query = preprocess_corpus([query])[0]

        # Embed the query (1 sentence) using the same embedder
        query_embedding = embedder.encode([clean_query])

        # Search the FAISS index for the top-k closest documents
        distances, indices = search_index(
            index=index,
            doc_embeddings=doc_embeddings,
            query_embedding=query_embedding,
            top_k=TOP_K,
        )

        # Prepare results and doc texts for possible LLM use
        results = []
        docs_for_llm: List[str] = []

        for rank, (score, idx) in enumerate(zip(distances[0], indices[0]), start=1):
            doc_text = texts[idx]
            label = targets[idx]
            category = target_names[label]

            results.append(
                {
                    "rank": rank,
                    "score": float(score),
                    "category": category,
                    "text": doc_text,
                }
            )

            # Full doc text will be truncated inside the LLM helper
            docs_for_llm.append(doc_text)

        # --- Optional LLM answer step ----------------------------------------
        # Try to get an LLM-generated answer based on the retrieved documents.
        # If no API key / package / etc., this will return None and we gracefully
        # fall back to plain retrieval results.
        llm_answer = answer_with_llm(query, docs_for_llm)

        if llm_answer is not None:
            # We successfully got an answer from the LLM.
            print("\n=== AI Answer (LLM, based on retrieved documents) ===\n")
            print(llm_answer)
            print("\n=== Underlying retrieved documents ===")
        else:
            # No LLM available -> we stay in classic semantic search mode.
            print("\n[INFO] LLM not available. Showing raw semantic search results.\n")

        # --- Always show the raw FAISS retrieval results ---------------------
        print("Top results:\n" + "-" * 80)
        for r in results:
            print(
                f"[{r['rank']}] (score: {r['score']:.3f})  "
                f"Category: {r['category']}"
            )
            # Show only a snippet of each document to keep output readable
            snippet = r["text"].strip().replace("\n", " ")
            print(snippet[:400] + "...")
            print("-" * 80)
        print()
