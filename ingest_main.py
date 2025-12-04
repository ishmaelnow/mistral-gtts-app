"""
ingest_main.py

Small helper script to ingest toll files into the SQLite database.

Usage (from your project root):
    source ~/venvs/ml-labs/bin/activate
    python ingest_main.py data/Nov-Dec.csv
"""

import sys
from toll_app.ingest import ingest_files


def main():
    # Take file paths from command-line arguments
    if len(sys.argv) < 2:
        print("Usage: python ingest_main.py <file1> [<file2> ...]")
        sys.exit(1)

    file_paths = sys.argv[1:]
    ingest_files(file_paths)


if __name__ == "__main__":
    main()
