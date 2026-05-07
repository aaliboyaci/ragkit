"""Document loading.

A :class:`Document` is the raw unit of ingestion: some text plus a ``source``
label (usually a file path) and free-form metadata. Loaders turn files on disk
into ``Document`` objects.

Supported out of the box: ``.txt`` and ``.md``. ``.pdf`` is supported when the
optional ``pypdf`` dependency is installed (``pip install ragkit[pdf]``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}


@dataclass
class Document:
    """A single source document."""

    text: str
    source: str
    metadata: Dict[str, str] = field(default_factory=dict)


def load_file(path: str | os.PathLike) -> Document:
    """Load a single file into a :class:`Document`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"No such file: {p}")

    suffix = p.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        text = p.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".pdf":
        text = _read_pdf(p)
    else:
        raise ValueError(
            f"Unsupported file type {suffix!r}. Supported: "
            f"{', '.join(sorted(TEXT_SUFFIXES))}, .pdf"
        )

    return Document(text=text, source=str(p), metadata={"suffix": suffix})


def load_directory(path: str | os.PathLike, *, recursive: bool = True) -> List[Document]:
    """Load every supported file under ``path`` into a list of documents."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"No such directory: {root}")

    pattern = "**/*" if recursive else "*"
    supported = TEXT_SUFFIXES | {".pdf"}
    docs: List[Document] = []
    for entry in sorted(root.glob(pattern)):
        if entry.is_file() and entry.suffix.lower() in supported:
            docs.append(load_file(entry))
    if not docs:
        raise ValueError(f"No supported documents found under {root}")
    return docs


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - exercised only without pypdf
        raise ImportError(
            "Reading PDFs requires the optional 'pypdf' dependency. "
            "Install it with: pip install ragkit[pdf]"
        ) from exc

    reader = PdfReader(str(path))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)
