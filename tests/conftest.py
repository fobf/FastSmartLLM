#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pytest fixtures for FastSmartLLM."""
import sqlite3
from pathlib import Path
import pytest


@pytest.fixture
def sqlite_db(tmp_path: Path):
    """Provides a temporary SQLite database with WAL mode enabled."""
    db_file = tmp_path / "test.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.commit()
    yield conn
    conn.close()
