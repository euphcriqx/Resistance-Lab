"""Compatibility launcher for the Resistance Lab FastAPI server.

Usage: python server.py
Environment:
  RESISTANCE_LAB_DB_PATH  Optional SQLite database path.
  RESISTANCE_LAB_PORT     Optional port (default 8765).
  HOST                    Optional bind host (default 127.0.0.1).
  PORT                    Platform-provided port; takes precedence over RESISTANCE_LAB_PORT.
"""
from __future__ import annotations

import os

import uvicorn


def main() -> None:
    port = int(os.environ.get("PORT", os.environ.get("RESISTANCE_LAB_PORT", "8765")))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Resistance Lab at http://{host}:{port}")
    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
