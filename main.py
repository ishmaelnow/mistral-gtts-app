"""
main.py

Entry point for the whole application.
We keep it very small: just call the CLI runner.
"""

from semantic_search.cli import run_cli


if __name__ == "__main__":
    run_cli()
