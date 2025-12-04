"""
config.py

Central place for app settings so we don't hard-code values everywhere.
"""

# URL of the Universal Sentence Encoder model on TensorFlow Hub
USE_MODEL_URL = "https://tfhub.dev/google/universal-sentence-encoder/4"

# How many documents from the 20 Newsgroups dataset to use.
# Set to None to use ALL available train documents.
MAX_DOCS = 5000  # you can bump this later once batching works

# Number of search results to show for each query
TOP_K = 5

# NEW: how many sentences we send to the model at once
# Smaller batch = less memory used, but a bit slower.
# 32 or 64 is usually safe on a typical laptop.
BATCH_SIZE = 64
