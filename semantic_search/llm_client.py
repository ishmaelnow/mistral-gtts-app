"""
llm_client.py

Optional LLM helper for our semantic search app.

Goals:
- If an OpenAI API key and package are available, use the LLM to
  summarize / answer based on retrieved documents.
- If anything is missing (no key, no package, runtime error),
  we fail *gracefully* and fall back to retrieval-only mode.
"""

from typing import List, Optional
import os

from dotenv import load_dotenv

# Try importing OpenAI. If it's not installed, we'll handle that gracefully.
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None  # type: ignore[assignment]

# Load environment variables from .env if present
load_dotenv()


def _get_llm_client() -> tuple[Optional["OpenAI"], Optional[str]]:
    """
    Create and return an OpenAI client + model name if everything is configured.

    Returns:
        (client, model_name) or (None, None) if not available.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # If either the package or the key is missing, we can't use LLM.
    if OpenAI is None:
        print("[WARN] OpenAI package not installed. Running in retrieval-only mode.")
        return None, None

    if not api_key:
        print("[WARN] OPENAI_API_KEY not set. Running in retrieval-only mode.")
        return None, None

    try:
        client = OpenAI(api_key=api_key)
    except Exception as exc:  # extremely defensive
        print(f"[WARN] Failed to create OpenAI client: {exc}")
        return None, None

    return client, model_name


def answer_with_llm(query: str, documents: List[str]) -> Optional[str]:
    """
    Ask the LLM to answer the user's query using the retrieved documents.

    If anything goes wrong (no key, no client, API error), we return None
    and let the caller fall back to plain retrieval output.

    Args:
        query:     The original user query string.
        documents: List of text snippets from the top retrieved docs.

    Returns:
        A string answer from the LLM, or None if LLM is unavailable.
    """
    client, model_name = _get_llm_client()
    if client is None or model_name is None:
        # LLM is not available; caller should fall back.
        return None

    # Build a compact context from the retrieved docs.
    # We keep things short to avoid hitting token limits.
    context_pieces = []
    for i, doc in enumerate(documents, start=1):
        snippet = doc.replace("\n", " ").strip()
        context_pieces.append(f"Document {i}: {snippet[:800]}")  # truncate each doc

    context_text = "\n\n".join(context_pieces)

    # Prepare the LLM prompt.
    system_msg = (
        "You are a helpful assistant that answers questions based ONLY "
        "on the provided documents. If the documents are not sufficient "
        "to answer confidently, say that clearly."
    )

    user_msg = (
        f"User question:\n{query}\n\n"
        "Here are the retrieved documents:\n"
        f"{context_text}\n\n"
        "Please answer the question using ONLY the information above. "
        "Do not invent facts."
    )

    try:
        # Using chat.completions interface (current OpenAI Python client).
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,  # lower = more focused, less creative
        )

        answer = response.choices[0].message.content
        return answer.strip() if answer else None

    except Exception as exc:
        # Any error: log a warning and let the app fall back gracefully.
        print(f"[WARN] LLM call failed: {exc}")
        return None
