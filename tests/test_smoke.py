#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Smoke test suite for FastSmartLLM."""
from pathlib import Path


def test_package_layout_and_gitignore():
    root = Path(__file__).parent.parent

    # 1. Verify .gitignore exists and guards media/artifacts
    gi_path = root / ".gitignore"
    assert gi_path.exists(), ".gitignore missing"
    gi_content = gi_path.read_text(encoding="utf-8")
    assert "*.mp4" in gi_content
    assert "*.safetensors" in gi_content

    # 2. Verify PEP 561 py.typed marker and pyproject.toml exist
    assert (root / "src" / "fast_smart_llm" / "py.typed").is_file(), "py.typed missing"
    assert (root / "pyproject.toml").is_file(), "pyproject.toml missing"


def test_package_entrypoint():
    import fast_smart_llm

    assert hasattr(fast_smart_llm, "__version__")
    assert hasattr(fast_smart_llm, "FastSmartClient")
    assert hasattr(fast_smart_llm, "StreamContext")
    assert hasattr(fast_smart_llm, "TransportRequest")
