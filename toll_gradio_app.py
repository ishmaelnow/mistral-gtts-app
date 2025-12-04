"""
toll_gradio_app.py

Gradio UI for the Toll RAG app.

Features:
- Upload toll files (CSV/XML/PDF).
- Ingest them into SQLite via toll_app.ingest.ingest_files().
- Rebuild USE + FAISS index over all charges.
- Ask natural language questions and get strict-RAG answers.
"""

from typing import List

import gradio as gr

from toll_app.ingest import ingest_files
from toll_app.search_engine import rebuild_index, query_tolls


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------

def upload_and_index(files: List[gr.File]) -> str:
    """
    Callback for the "Upload files" button.

    - Takes uploaded files from Gradio (each has a .name path on disk).
    - Ingests them into the SQLite database.
    - Rebuilds the FAISS + USE index.
    - Returns a status string.
    """
    if not files:
        return "[WARN] Please upload at least one file."

    paths = [f.name for f in files]
    ingest_files(paths)
    msg = rebuild_index()
    return f"[INFO] Ingested {len(paths)} file(s).\n{msg}"


def ask_query(query: str, top_k: int) -> str:
    """
    Callback for the question box.

    - Runs semantic search + strict-RAG LLM on the toll charges.
    - Returns markdown to display.
    """
    answer_text, _ = query_tolls(query, top_k=top_k)
    return answer_text


# ---------------------------------------------------------------------------
# Build Gradio interface
# ---------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    with gr.Blocks(title="Toll Charges RAG Explorer") as demo:
        gr.Markdown(
            """
            # 🚗 Toll Charges RAG Explorer

            1. **Upload** your toll CSV/XML/PDF files.
            2. Click **Ingest & Rebuild Index**.
            3. Ask questions like:
               - "Show all charges for plate ABC123"
               - "How much did TollTag 123456 spend in December?"
               - "Summarize my toll usage in November."
            """
        )

        with gr.Tab("1️⃣ Upload & Index"):
            file_input = gr.File(
                label="Upload toll files (CSV, XML, PDF)",
                file_count="multiple",
                file_types=[".csv", ".xml", ".pdf"],
            )
            upload_button = gr.Button("Ingest & Rebuild Index")
            upload_status = gr.Markdown()

            upload_button.click(
                fn=upload_and_index,
                inputs=[file_input],
                outputs=[upload_status],
            )

        with gr.Tab("2️⃣ Ask Questions"):
            query_box = gr.Textbox(
                label="Ask a question about your toll charges",
                placeholder="e.g., Show all charges for plate ABC123 in November",
            )
            top_k_slider = gr.Slider(
                minimum=1,
                maximum=20,
                value=5,
                step=1,
                label="Top-K results to consider",
            )
            answer_box = gr.Markdown(label="Answer")

            query_box.submit(
                fn=ask_query,
                inputs=[query_box, top_k_slider],
                outputs=[answer_box],
            )
            # Also trigger on a button click if you like
            ask_button = gr.Button("Ask")
            ask_button.click(
                fn=ask_query,
                inputs=[query_box, top_k_slider],
                outputs=[answer_box],
            )

    return demo


if __name__ == "__main__":
    app = build_app()
    # You can change share=True if you want an external link
    app.launch()
