"""
preprocess.py

Contains simple text cleaning utilities.
We don't need to overdo it for this demo.
"""

import re
from typing import List


def clean_text(text: str) -> str:
    """
    Very simple text cleaner:
    - Lowercase
    - Remove non-letter characters (keep spaces)
    - Collapse multiple spaces

    This is just to reduce noise before we send text to the encoder.
    """
    # Lowercase for consistency
    text = text.lower()

    # Replace anything that is not a letter with a space
    text = re.sub(r"[^a-z]+", " ", text)

    # Collapse multiple spaces into a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_corpus(texts: List[str]) -> List[str]:
    """
    Apply clean_text to each document in the corpus.
    """
    return [clean_text(t) for t in texts]
