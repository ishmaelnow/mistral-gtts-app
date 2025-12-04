"""
ingest.py

Ingestion layer for toll charges.

- Supports CSV files like your NTTA exports.
- Has stubs for XML and PDF so we can extend later.
- Normalizes everything into a common "charge row" schema
  that db.insert_charges() can store.
"""

import os
import re
from datetime import datetime
from typing import List, Dict, Any, Iterable, Optional

import pandas as pd

from .db import init_db, insert_charges


# ---------------------------------------------------------------------------
# Helpers for parsing weird formats (Excel Text() formulas, $ amounts, etc.)
# ---------------------------------------------------------------------------

def _parse_excel_text_datetime(val: Any) -> Optional[str]:
    """
    Parse values like:
        =Text("12/01/2025 22:34:16","mm/dd/yyyy HH:mm:ss")
    into ISO8601 datetime strings:
        "2025-12-01T22:34:16"

    If parsing fails, we return None or a raw string.
    """
    if pd.isna(val):
        return None

    s = str(val).strip()

    # Try to extract the inner "12/01/2025 22:34:16" from the Text(...) formula.
    m = re.search(r'Text\("([^"]+)"', s)
    if not m:
        # Maybe it's already a plain date string; we keep it as-is.
        return s

    inner = m.group(1)

    # Try a couple of typical datetime formats
    for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
        try:
            dt_obj = datetime.strptime(inner, fmt)
            return dt_obj.isoformat(timespec="seconds")
        except ValueError:
            continue

    # Fallback: return the raw inner text if we can't parse.
    return inner


def _parse_currency(val: Any) -> Optional[float]:
    """
    Parse currency strings like:
        -$5.10, $4.65, (5.10), etc.
    into Python floats.

    Returns:
        float or None
    """
    if pd.isna(val):
        return None

    s = str(val).strip()

    # Remove $ and commas
    s = s.replace("$", "").replace(",", "")

    # Handle parentheses for negative amounts (e.g. "(5.10)")
    sign = 1.0
    if s.startswith("(") and s.endswith(")"):
        sign = -1.0
        s = s[1:-1].strip()

    try:
        return sign * float(s)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# CSV ingestion for NTTA-style exports
# ---------------------------------------------------------------------------

def ingest_csv_file(path: str) -> List[Dict[str, Any]]:
    """
    Ingest a single CSV file containing toll charges into normalized rows.

    This function is tailored to your NTTA export layout, e.g. columns like:
        - "Posted Date/Time"
        - "Transaction Entry Date/Time"
        - "Transaction Exit Date/Time"
        - "Transaction ID"
        - "Location"
        - "TollTag ID"
        - "Plate"
        - "Transaction Type"
        - "Transaction Description"
        - "Balance Before"
        - "Transaction Amount"
        - "Balance After"
    """
    df = pd.read_csv(path)

    normalized_rows: List[Dict[str, Any]] = []

    for _, row in df.iterrows():
        posted_dt = _parse_excel_text_datetime(row.get("Posted Date/Time"))
        entry_dt = _parse_excel_text_datetime(row.get("Transaction Entry Date/Time"))
        exit_dt = _parse_excel_text_datetime(row.get("Transaction Exit Date/Time"))

        amount = _parse_currency(row.get("Transaction Amount"))
        balance_before = _parse_currency(row.get("Balance Before"))
        balance_after = _parse_currency(row.get("Balance After"))

        transaction_id = str(row.get("Transaction ID")) if not pd.isna(row.get("Transaction ID")) else None

        location = row.get("Location")
        tolltag_id = row.get("TollTag ID")
        plate = row.get("Plate")
        transaction_type = row.get("Transaction Type")
        description = row.get("Transaction Description")

        # Keep the raw CSV line as a string for debugging or RAG context if needed
        raw_text = " | ".join(
            f"{col}: {row.get(col)}" for col in df.columns
        )

        normalized_rows.append(
            {
                "posted_datetime": posted_dt,
                "entry_datetime": entry_dt,
                "exit_datetime": exit_dt,
                "transaction_id": transaction_id,
                "location": location,
                "tolltag_id": tolltag_id,
                "plate": plate,
                "transaction_type": transaction_type,
                "description": description,
                "amount": amount,
                "balance_before": balance_before,
                "balance_after": balance_after,
                "source_file": os.path.basename(path),
                "raw_text": raw_text,
            }
        )

    return normalized_rows


# ---------------------------------------------------------------------------
# XML ingestion (stub – needs actual format)
# ---------------------------------------------------------------------------

def ingest_xml_file(path: str) -> List[Dict[str, Any]]:
    """
    Stub for XML ingestion.

    You would parse the XML here, extract fields like date, amount, plate,
    tolltag_id, etc., and normalize them into the same schema as CSV.

    For now, we just return an empty list to avoid breaking anything.
    """
    print(f"[WARN] XML ingestion not implemented yet for: {path}")
    return []


# ---------------------------------------------------------------------------
# PDF ingestion (stub – needs actual format)
# ---------------------------------------------------------------------------

def ingest_pdf_file(path: str) -> List[Dict[str, Any]]:
    """
    Stub for PDF ingestion.

    You would:
      - Use a PDF library (e.g. pdfplumber) to extract table rows
      - Parse each row for date, location, amount, plate, etc.
      - Normalize to the same schema.

    For now, we just return an empty list.
    """
    print(f"[WARN] PDF ingestion not implemented yet for: {path}")
    return []


# ---------------------------------------------------------------------------
# Top-level multi-file ingestion
# ---------------------------------------------------------------------------

def ingest_files(paths: Iterable[str]) -> None:
    """
    Ingest multiple files (csv, xml, pdf) into the `charges` table.

    This function:
    - Initializes the DB (creates table if needed)
    - Detects file type by extension
    - Calls the appropriate ingestion function
    - Inserts all normalized rows into SQLite
    """
    init_db()

    all_rows: List[Dict[str, Any]] = []

    for path in paths:
        ext = os.path.splitext(path)[1].lower()

        if ext == ".csv":
            print(f"[INFO] Ingesting CSV file: {path}")
            rows = ingest_csv_file(path)
        elif ext in (".xml", ".xsd"):
            print(f"[INFO] Ingesting XML file: {path}")
            rows = ingest_xml_file(path)
        elif ext in (".pdf",):
            print(f"[INFO] Ingesting PDF file: {path}")
            rows = ingest_pdf_file(path)
        else:
            print(f"[WARN] Unsupported file type for ingestion: {path}")
            rows = []

        print(f"  -> normalized {len(rows)} rows from {os.path.basename(path)}")
        all_rows.extend(rows)

    if all_rows:
        print(f"[INFO] Inserting total of {len(all_rows)} rows into database...")
        insert_charges(all_rows)
        print("[INFO] Done inserting charges.")
    else:
        print("[INFO] No rows to insert (no supported files or all stubs).")
