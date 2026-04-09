"""Column-oriented storage layer."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np


class ColumnStore:
    """Loads CSV data into a dictionary-of-arrays representation."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._cache: Dict[str, Dict[str, np.ndarray]] = {}

    def load_table(self, table_name: str) -> Dict[str, np.ndarray]:
        normalized = table_name.lower()
        if normalized not in self._cache:
            file_path = self._resolve_table_path(normalized)
            with file_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
            self._cache[normalized] = self._build_columns(rows, normalized)
        return self._cache[normalized]

    def _resolve_table_path(self, table_name: str) -> Path:
        direct = self.data_dir / f"{table_name}.csv"
        if direct.exists():
            return direct

        fallback = self.data_dir / "sample.csv"
        if fallback.exists():
            return fallback

        raise FileNotFoundError(f"No CSV found for table '{table_name}' in {self.data_dir}")

    def _build_columns(self, rows: list[dict[str, str]], table_name: str) -> Dict[str, np.ndarray]:
        if not rows:
            return {}

        columns: Dict[str, np.ndarray] = {}
        headers = list(rows[0].keys())
        for header in headers:
            values = [self._coerce_value(row[header]) for row in rows]
            array = np.array(values)
            columns[header] = array
            columns[f"{table_name}.{header}"] = array
        return columns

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
