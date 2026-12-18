"""Compatibility launcher for the Resistance Lab FastAPI server.

Usage: python server.py
Environment:
  RESISTANCE_LAB_DB_PATH  Optional SQLite database path.
  RESISTANCE_LAB_PORT     Optional port (default 8765).
"""
from __future__ import annotations

import os

import uvicorn


def main() -> None:
    port = int(os.environ.get("RESISTANCE_LAB_PORT", "8765"))
    print(f"Resistance Lab at http://127.0.0.1:{port}")
    uvicorn.run("backend.main:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
