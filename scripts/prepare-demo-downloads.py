"""Refresh downloadable copies from the canonical demo notebooks before rendering.

Run manually with: python3 scripts/prepare-demo-downloads.py
Only changed copies are written, to avoid unnecessary preview rebuilds.
"""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]
destination = root / "downloads"
destination.mkdir(exist_ok=True)
for source in sorted((root / "book").glob("demo-chapter-*.ipynb")):
    target = destination / source.name
    if not target.exists() or source.read_bytes() != target.read_bytes():
        shutil.copyfile(source, target)
