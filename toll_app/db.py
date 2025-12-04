"""
db.py

SQLite helper functions for storing and querying toll charges.

We normalize ALL file types (csv, xml, pdf, etc.) into
a single `charges` table so the rest of the app has
one clean source of truth.
"""

import sqlite3
from typing import Iterable, Dict, Any

from .config import DB_PATH


def get_connection() -> sqlite3.Connection:
    """
    Open a connection to the SQLite database.
    `check_same_thread=False` if you later want to use it across threads.
    """
    conn = sqlite3.connect(DB_PATH)
    return conn


def init_db() -> None:
    """
    Create the `charges` table if it does not exist yet.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS charges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                posted_datetime   TEXT,
                entry_datetime    TEXT,
                exit_datetime     TEXT,
                transaction_id    TEXT,
                location          TEXT,
                tolltag_id        TEXT,
                plate             TEXT,
                transaction_type  TEXT,
                description       TEXT,
                amount            REAL,
                balance_before    REAL,
                balance_after     REAL,
                source_file       TEXT,
                raw_text          TEXT
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def insert_charges(rows: Iterable[Dict[str, Any]]) -> None:
    """
    Insert many normalized charge rows into the `charges` table.

    Each row is a dict with keys matching the columns defined above.
    Missing keys will be stored as NULL.
    """
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.executemany(
            """
            INSERT INTO charges (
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
            ) VALUES (
                :posted_datetime,
                :entry_datetime,
                :exit_datetime,
                :transaction_id,
                :location,
                :tolltag_id,
                :plate,
                :transaction_type,
                :description,
                :amount,
                :balance_before,
                :balance_after,
                :source_file,
                :raw_text
            );
            """,
            list(rows),
        )
        conn.commit()
    finally:
        conn.close()
