"""Lightweight SQL parser for the mini query engine.

This parser intentionally supports a constrained SQL subset so the rest of the
engine can be implemented in clearly separated stages:

- SELECT ... FROM ...
- Optional INNER JOIN ... ON ...
- Optional WHERE with AND-connected predicates
- Optional GROUP BY ...

The output is a structured dictionary suitable for logical planning.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


CLAUSE_PATTERN = re.compile(
    r"""
    ^\s*SELECT\s+(?P<select>.+?)
    \s+FROM\s+(?P<from>.+?)
    (?:\s+WHERE\s+(?P<where>.+?))?
    (?:\s+GROUP\s+BY\s+(?P<group_by>.+?))?
    \s*$
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

PREDICATE_PATTERN = re.compile(
    r"^\s*([a-zA-Z_][\w\.]*)\s*(=|!=|>=|<=|>|<)\s*(.+?)\s*$"
)


@dataclass
class TableRef:
    table: str
    alias: Optional[str] = None

    def to_dict(self) -> Dict[str, Optional[str]]:
        return {"table": self.table, "alias": self.alias}


class SQLParser:
    """Parses a limited SQL dialect into a JSON-like dictionary."""

    def parse(self, sql: str) -> Dict[str, Any]:
        cleaned = self._normalize_sql(sql)
        sections = self._split_sections(cleaned)

        if "select" not in sections or "from" not in sections:
            raise ValueError("Query must contain SELECT and FROM clauses")

        parsed_from, joins = self._parse_from_and_joins(sections["from"])
        where_clause = self._parse_where(sections.get("where"))
        group_by = self._parse_csv_list(sections.get("group by"))

        return {
            "select": self._parse_csv_list(sections["select"]),
            "from": parsed_from.to_dict(),
            "joins": joins,
            "where": where_clause,
            "group_by": group_by,
        }

    def parse_to_json(self, sql: str) -> str:
        return json.dumps(self.parse(sql), indent=2)

    def _normalize_sql(self, sql: str) -> str:
        sql = sql.strip().rstrip(";")
        if not sql:
            raise ValueError("Empty SQL query")
        return re.sub(r"\s+", " ", sql)

    def _split_sections(self, sql: str) -> Dict[str, str]:
        match = CLAUSE_PATTERN.match(sql)
        if not match:
            raise ValueError("Unsupported SQL statement")

        sections: Dict[str, str] = {}
        for key, value in match.groupdict().items():
            if value is not None:
                sections[key.replace("_", " ")] = value.strip()
        return sections

    def _parse_from_and_joins(self, from_clause: str) -> Tuple[TableRef, List[Dict[str, Any]]]:
        join_split = re.split(r"\b(?:INNER\s+JOIN|JOIN)\b", from_clause, flags=re.IGNORECASE)
        base_table = self._parse_table_ref(join_split[0].strip())

        joins: List[Dict[str, Any]] = []
        join_matches = re.finditer(
            r"\b(?:INNER\s+JOIN|JOIN)\b\s+(.+?)\s+\bON\b\s+(.+?)(?=(?:\bINNER\s+JOIN\b|\bJOIN\b|$))",
            from_clause,
            flags=re.IGNORECASE,
        )

        for match in join_matches:
            table_ref = self._parse_table_ref(match.group(1).strip())
            left, op, right = self._parse_predicate(match.group(2).strip(), allow_literals=False)
            joins.append(
                {
                    "type": "inner",
                    "table": table_ref.to_dict(),
                    "condition": [left, op, right],
                }
            )

        return base_table, joins

    def _parse_table_ref(self, text: str) -> TableRef:
        parts = text.split()
        if len(parts) == 1:
            return TableRef(table=parts[0])
        if len(parts) == 2:
            return TableRef(table=parts[0], alias=parts[1])
        raise ValueError(f"Invalid table reference: {text}")

    def _parse_where(self, where_clause: Optional[str]) -> Optional[Any]:
        if not where_clause:
            return None

        predicates = [
            self._parse_predicate(part.strip(), allow_literals=True)
            for part in re.split(r"\bAND\b", where_clause, flags=re.IGNORECASE)
            if part.strip()
        ]

        if len(predicates) == 1:
            left, op, right = predicates[0]
            return [left, op, right]

        return [[left, op, right] for left, op, right in predicates]

    def _parse_predicate(
        self, predicate: str, allow_literals: bool
    ) -> Tuple[str, str, Any]:
        match = PREDICATE_PATTERN.match(predicate)
        if not match:
            raise ValueError(f"Unsupported predicate: {predicate}")

        left, operator, raw_right = match.groups()
        right = self._coerce_literal(raw_right) if allow_literals else raw_right.strip()
        return left, operator, right

    def _parse_csv_list(self, value: Optional[str]) -> List[str]:
        if not value:
            return []
        return [item.strip() for item in value.split(",") if item.strip()]

    def _coerce_literal(self, value: str) -> Any:
        value = value.strip()
        if value.startswith(("'", '"')) and value.endswith(("'", '"')):
            return value[1:-1]
        if re.fullmatch(r"-?\d+", value):
            return int(value)
        if re.fullmatch(r"-?\d+\.\d+", value):
            return float(value)
        return value


def parse_sql(sql: str) -> Dict[str, Any]:
    return SQLParser().parse(sql)


if __name__ == "__main__":
    sample_query = """
    SELECT users.name, COUNT(orders.id)
    FROM users
    INNER JOIN orders ON users.id = orders.user_id
    WHERE users.age > 25 AND users.country = 'IN'
    GROUP BY users.name
    """
    print(SQLParser().parse_to_json(sample_query))
