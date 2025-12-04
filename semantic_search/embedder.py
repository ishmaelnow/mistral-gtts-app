"""
embedder.py

Wraps the Universal Sentence Encoder (USE) model from TensorFlow Hub.
This module turns text into numeric vectors ("embeddings").

We now do this in SMALL BATCHES instead of all at once,
so we don't blow up RAM with big datasets.
"""

from typing import List, Optional

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub

from .config import USE_MODEL_URL, BATCH_SIZE


class SentenceEmbedder:
    """
    Small helper class that:
    - Loads the Universal Sentence Encoder once
    - Provides a method to encode a list of sentences into vectors
      using batching so we don't run out of memory.
    """

    def __init__(self, model_url: str = USE_MODEL_URL) -> None:
        # Load the model from TensorFlow Hub.
        # First run may download the model; later runs use the cache.
        print("[INFO] Loading Universal Sentence Encoder from TensorFlow Hub...")
        self._model = hub.load(model_url)
        print("[INFO] Model loaded.")

    def encode(self, sentences: List[str], batch_size: Optional[int] = None) -> np.ndarray:
        """
        Convert a list of sentences into a 2D NumPy array of shape
        (n_sentences, embedding_dim), using batching.

        Args:
            sentences:   list of text strings to embed.
            batch_size:  optional override for how many sentences we embed
                         at once. If None, we use config.BATCH_SIZE.

        Returns:
            np.ndarray: float32 matrix with one vector per sentence.
        """
        if batch_size is None:
            batch_size = BATCH_SIZE

        n_sentences = len(sentences)

        if n_sentences == 0:
            # Edge case: empty input -> empty 2D array
            return np.zeros((0, 0), dtype="float32")

        print(f"[INFO] Encoding {n_sentences} sentences in batches of {batch_size}...")

        all_batches = []  # this will hold each batch's embeddings

        # Walk over the list in chunks: [0:batch], [batch:2*batch], ...
        for start in range(0, n_sentences, batch_size):
            end = start + batch_size
            batch_sentences = sentences[start:end]

            print(f"  - Processing batch from {start} to {end - 1} (size {len(batch_sentences)})")

            # Call the USE model on this small batch.
            # Output is a TensorFlow tensor.
            batch_embeddings = self._model(batch_sentences)

            # Convert TensorFlow tensor -> NumPy array and append
            all_batches.append(batch_embeddings.numpy())

        # Stack all batches into a single 2D array: (total_n, embedding_dim)
        embeddings = np.vstack(all_batches).astype("float32")

        print(f"[INFO] Finished encoding. Final embeddings shape: {embeddings.shape}")

        return embeddings
