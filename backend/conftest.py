"""
conftest.py — Shared pytest fixtures for OTT Review Intelligence test suite
=============================================================================
Adds the backend/ directory to sys.path so tests can import app.* modules
without needing a package install.
"""

import sys
from pathlib import Path

# Make `backend/` importable as root
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
