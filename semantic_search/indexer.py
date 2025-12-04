"""
indexer.py

Responsible for:
- Building a FAISS index from document embeddings
- Searching the index with a query embedding
"""

from typing import Tuple, List

import numpy as np
import faiss


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index using inner product (IP) on L2-normalized vectors.

    Why this works:
    - If vectors are L2-normalized, inner product ≈ cosine similarity.
    """

    # Make a copy so we don't modify the original array accidentally
    emb_norm = embeddings.copy()

    # Normalize each vector to length 1 (L2 norm = 1)
    faiss.normalize_L2(emb_norm)

    # Number of dimensions in each embedding vector
    dim = emb_norm.shape[1]

    # IndexFlatIP = a simple, exact index that uses inner product similarity
    index = faiss.IndexFlatIP(dim)

    # Add all our document vectors to the index
    index.add(emb_norm)

    return index


def search_index(
    index: faiss.IndexFlatIP,
    doc_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    top_k: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index with a single query embedding.

    Args:
        index:          FAISS index built with build_faiss_index.
        doc_embeddings: Original doc embeddings (used for normalization).
        query_embedding: 1D or 2D NumPy array for the query.
        top_k:          How many results to return.

    Returns:
        distances: 2D array of similarity scores, shape (1, top_k)
        indices:   2D array of document indices, shape (1, top_k)
    """

    # Make sure query is 2D: (1, dim)
    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    # Normalize query as well so the similarity is cosine-like
    query_norm = query_embedding.copy()
    faiss.normalize_L2(query_norm)

    # Perform the search
    distances, indices = index.search(query_norm, top_k)

    return distances, indices
