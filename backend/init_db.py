"""Initialize the SQLite database.

Usage: python -m backend.init_db
"""
from __future__ import annotations

from .config import resolve_db_path
from .database import Database


def main() -> None:
    path = resolve_db_path()
    Database(path)
    print(f"Initialized Resistance Lab database at {path}")


if __name__ == "__main__":
    main()
