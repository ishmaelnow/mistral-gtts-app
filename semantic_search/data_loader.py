"""
data_loader.py

Responsible for loading the 20 Newsgroups dataset.
Keeping this separate makes the rest of the code cleaner.
"""

from typing import List, Tuple
from sklearn.datasets import fetch_20newsgroups

from .config import MAX_DOCS


def load_20newsgroups() -> Tuple[List[str], List[int], list]:
    """
    Load the training portion of the 20 Newsgroups dataset.

    Returns:
        texts:      List of raw post strings.
        targets:    List of integer labels (which category each post belongs to).
        target_names: List of category names, where index = label.
    """
    # subset='train' -> only training documents (enough for our demo)
    # remove headers, footers, quotes to focus on main content
    newsgroups_train = fetch_20newsgroups(
        subset="train",
        remove=("headers", "footers", "quotes"),
    )

    texts = newsgroups_train.data
    targets = newsgroups_train.target
    target_names = newsgroups_train.target_names

    # Optionally trim the dataset to MAX_DOCS for speed
    if MAX_DOCS is not None and MAX_DOCS < len(texts):
        texts = texts[:MAX_DOCS]
        targets = targets[:MAX_DOCS]

    return texts, targets, target_names
