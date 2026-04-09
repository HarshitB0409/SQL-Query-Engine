"""Row-oriented storage layer."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


class RowStore:
    """Loads CSV data into a list-of-dicts representation."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._cache: Dict[str, List[Dict[str, object]]] = {}

    def load_table(self, table_name: str) -> List[Dict[str, object]]:
        normalized = table_name.lower()
        if normalized not in self._cache:
            file_path = self._resolve_table_path(normalized)
            with file_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = [self._normalize_row(row, normalized) for row in reader]
            self._cache[normalized] = rows
        return self._cache[normalized]

    def _resolve_table_path(self, table_name: str) -> Path:
        direct = self.data_dir / f"{table_name}.csv"
        if direct.exists():
            return direct

        fallback = self.data_dir / "sample.csv"
        if fallback.exists():
            return fallback

        raise FileNotFoundError(f"No CSV found for table '{table_name}' in {self.data_dir}")

    def _normalize_row(self, row: Dict[str, str], table_name: str) -> Dict[str, object]:
        normalized: Dict[str, object] = {}
        for key, value in row.items():
            coerced = self._coerce_value(value)
            normalized[key] = coerced
            normalized[f"{table_name}.{key}"] = coerced
        return normalized

    def _coerce_value(self, value: str) -> object:
        value = value.strip()
        if value == "":
            return value
        try:
            return int(value)
        except ValueError:
            pass
        try:
            return float(value)
        except ValueError:
            return value
