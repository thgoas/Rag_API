from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass
class Document:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt"}

    def load(self, path: str | Path) -> Document:
        path = Path(path)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )
        return Document(
            content=self._read_content(path),
            metadata=self._extract_metadata(path),
        )

    def _extract_metadata(self, path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {
            "filename": path.name,
            "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "type": path.suffix.lstrip(".").lower(),
        }

    def _read_content(self, path: Path) -> str:
        dispatch = {".pdf": self._read_pdf, ".csv": self._read_csv, ".txt": self._read_txt}
        return dispatch[path.suffix.lower()](path)

    def _read_pdf(self, path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _read_csv(self, path: Path) -> str:
        rows: list[str] = []
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                rows.append(", ".join(f"{k}: {v}" for k, v in row.items()))
        return "\n".join(rows)

    def _read_txt(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")
