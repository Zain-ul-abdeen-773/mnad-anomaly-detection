"""Small CSV logger for training metrics."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable


class CSVLogger:
    """Append rows to a CSV and write a header only for a new file."""

    def __init__(self, path: str | Path, fieldnames: Iterable[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = list(fieldnames)
        needs_header = not self.path.exists() or self.path.stat().st_size == 0
        self.handle = self.path.open("a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fieldnames)
        if needs_header:
            self.writer.writeheader()
            self.handle.flush()

    def log(self, row: dict[str, object]) -> None:
        self.writer.writerow(row)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
