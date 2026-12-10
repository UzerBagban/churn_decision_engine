"""Executive retention report generation."""

from __future__ import annotations

from pathlib import Path


def write_markdown_summary(output_path: Path, title: str, body: str) -> Path:
    """Write a markdown retention report to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return output_path
