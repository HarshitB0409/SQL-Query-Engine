"""Shared execution helpers for row and vectorized backends."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np


AGGREGATE_PATTERN = re.compile(
    r"^(COUNT|SUM)\s*\(\s*(\*|[a-zA-Z_][\w\.]*)\s*\)$",
    flags=re.IGNORECASE,
)


def parse_aggregate_expression(expression: str) -> Dict[str, str] | None:
    match = AGGREGATE_PATTERN.match(expression)
    if not match:
        return None
    function_name, column = match.groups()
    return {"function": function_name.upper(), "column": column}


def resolve_value(record: Dict[str, Any], reference: Any) -> Any:
    if not isinstance(reference, str):
        return reference
    if reference in record:
        return record[reference]
    if "." in reference:
        return record.get(reference)
    return record.get(reference, reference)


def compare_values(left: Any, operator: str, right: Any) -> bool:
    if operator == "=":
        return left == right
    if operator == "!=":
        return left != right
    if operator == ">":
        return left > right
    if operator == "<":
        return left < right
    if operator == ">=":
        return left >= right
    if operator == "<=":
        return left <= right
    raise ValueError(f"Unsupported operator: {operator}")


def row_matches_predicates(row: Dict[str, Any], predicates: List[List[Any]]) -> bool:
    return all(compare_values(resolve_value(row, left), op, resolve_value(row, right)) for left, op, right in predicates)


def project_rows(rows: List[Dict[str, Any]], columns: List[str]) -> List[Dict[str, Any]]:
    if columns == ["*"]:
        return rows

    projected: List[Dict[str, Any]] = []
    for row in rows:
        current: Dict[str, Any] = {}
        for column in columns:
            aggregate = parse_aggregate_expression(column)
            if aggregate:
                current[column] = row.get(column)
            else:
                current[column] = resolve_value(row, column)
        projected.append(current)
    return projected


def aggregate_rows(
    rows: List[Dict[str, Any]], group_by: List[str], aggregates: List[Dict[str, str]]
) -> List[Dict[str, Any]]:
    if not aggregates:
        return rows

    grouped: Dict[tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    if group_by:
        for row in rows:
            key = tuple(resolve_value(row, column) for column in group_by)
            grouped[key].append(row)
    else:
        grouped[tuple()] = rows

    results: List[Dict[str, Any]] = []
    for key, group_rows in grouped.items():
        result_row: Dict[str, Any] = {}
        for index, column in enumerate(group_by):
            result_row[column] = key[index]
        for aggregate in aggregates:
            expression = f"{aggregate['function']}({aggregate['column']})"
            if aggregate["function"] == "COUNT":
                if aggregate["column"] == "*":
                    result_row[expression] = len(group_rows)
                else:
                    result_row[expression] = sum(
                        1 for row in group_rows if resolve_value(row, aggregate["column"]) is not None
                    )
            elif aggregate["function"] == "SUM":
                result_row[expression] = sum(
                    resolve_value(row, aggregate["column"]) for row in group_rows
                )
            else:
                raise ValueError(f"Unsupported aggregate: {aggregate['function']}")
        results.append(result_row)
    return results


def materialize_column_batch(columns: Dict[str, np.ndarray], start: int, end: int) -> List[Dict[str, Any]]:
    if not columns:
        return []
    keys = list(columns.keys())
    size = end - start
    rows: List[Dict[str, Any]] = []
    for offset in range(size):
        row: Dict[str, Any] = {}
        for key in keys:
            value = columns[key][start + offset]
            row[key] = value.item() if hasattr(value, "item") else value
        rows.append(row)
    return rows


def filter_columns(columns: Dict[str, np.ndarray], predicates: List[List[Any]]) -> Dict[str, np.ndarray]:
    if not columns:
        return columns

    mask = np.ones(len(next(iter(columns.values()))), dtype=bool)

    for left, op, right in predicates:
        left_values = columns[left] if isinstance(left, str) and left in columns else left
        right_values = columns[right] if isinstance(right, str) and right in columns else right
        current_mask = _vector_compare(left_values, op, right_values)
        mask &= current_mask

    return {key: values[mask] for key, values in columns.items()}


def project_columns(columns: Dict[str, np.ndarray], select_list: List[str]) -> Dict[str, np.ndarray]:
    if select_list == ["*"]:
        return columns

    return {expression: columns[expression] for expression in select_list}


def aggregate_columns(
    columns: Dict[str, np.ndarray], group_by: List[str], aggregates: List[Dict[str, str]]
) -> Dict[str, np.ndarray]:
    if not aggregates:
        return columns

    row_count = len(next(iter(columns.values()))) if columns else 0
    if not group_by:
        result: Dict[str, np.ndarray] = {}
        for aggregate in aggregates:
            expression = f"{aggregate['function']}({aggregate['column']})"
            if aggregate["function"] == "COUNT":
                result[expression] = np.array([row_count])
            elif aggregate["function"] == "SUM":
                result[expression] = np.array([np.sum(columns[aggregate["column"]])])
        return result

    group_keys = list(zip(*(columns[column].tolist() for column in group_by)))
    buckets: Dict[tuple[Any, ...], List[int]] = defaultdict(list)
    for index, key in enumerate(group_keys):
        buckets[key].append(index)

    result_lists: Dict[str, List[Any]] = {column: [] for column in group_by}
    for aggregate in aggregates:
        expression = f"{aggregate['function']}({aggregate['column']})"
        result_lists[expression] = []

    for key, indices in buckets.items():
        for index, column in enumerate(group_by):
            result_lists[column].append(key[index])
        for aggregate in aggregates:
            expression = f"{aggregate['function']}({aggregate['column']})"
            values = columns[aggregate["column"]][indices]
            if aggregate["function"] == "COUNT":
                result_lists[expression].append(len(indices))
            elif aggregate["function"] == "SUM":
                result_lists[expression].append(np.sum(values))

    return {key: np.array(value) for key, value in result_lists.items()}


def _vector_compare(left: np.ndarray, operator: str, right: np.ndarray) -> np.ndarray:
    if operator == "=":
        return left == right
    if operator == "!=":
        return left != right
    if operator == ">":
        return left > right
    if operator == "<":
        return left < right
    if operator == ">=":
        return left >= right
    if operator == "<=":
        return left <= right
    raise ValueError(f"Unsupported operator: {operator}")


def hash_join_rows(
    left_rows: List[Dict[str, Any]], right_rows: List[Dict[str, Any]], condition: List[Any]
) -> List[Dict[str, Any]]:
    left_key, operator, right_key = condition
    if operator != "=":
        raise ValueError("Only equality inner joins are supported in execution")

    build_rows = left_rows
    build_key = left_key
    probe_rows = right_rows
    probe_key = right_key
    build_left = True
    if len(right_rows) < len(left_rows):
        build_rows = right_rows
        build_key = right_key
        probe_rows = left_rows
        probe_key = left_key
        build_left = False

    hash_table: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for row in build_rows:
        hash_table[row[build_key]].append(row)

    joined_rows: List[Dict[str, Any]] = []
    for row in probe_rows:
        matches = hash_table.get(row[probe_key], [])
        for matched in matches:
            joined_rows.append({**matched, **row} if build_left else {**row, **matched})
    return joined_rows


def hash_join_columns(
    left_columns: Dict[str, np.ndarray], right_columns: Dict[str, np.ndarray], condition: List[Any]
) -> Dict[str, np.ndarray]:
    left_key, operator, right_key = condition
    if operator != "=":
        raise ValueError("Only equality inner joins are supported in execution")

    if not left_columns or not right_columns:
        return {}

    left_size = len(left_columns[left_key])
    right_size = len(right_columns[right_key])
    build_columns = left_columns
    build_key = left_key
    probe_columns = right_columns
    probe_key = right_key
    build_left = True
    if right_size < left_size:
        build_columns = right_columns
        build_key = right_key
        probe_columns = left_columns
        probe_key = left_key
        build_left = False

    hash_table: Dict[Any, List[int]] = defaultdict(list)
    for index, value in enumerate(build_columns[build_key]):
        key = value.item() if hasattr(value, "item") else value
        hash_table[key].append(index)

    probe_indices: List[int] = []
    build_indices: List[int] = []
    for probe_index, value in enumerate(probe_columns[probe_key]):
        key = value.item() if hasattr(value, "item") else value
        matches = hash_table.get(key, [])
        if not matches:
            continue
        probe_indices.extend([probe_index] * len(matches))
        build_indices.extend(matches)

    if not build_indices:
        combined = {**left_columns, **right_columns}
        return {key: values[:0] for key, values in combined.items()}

    build_take = np.asarray(build_indices, dtype=np.int64)
    probe_take = np.asarray(probe_indices, dtype=np.int64)
    if build_left:
        return {
            **{key: values[build_take] for key, values in build_columns.items()},
            **{key: values[probe_take] for key, values in probe_columns.items()},
        }
    return {
        **{key: values[probe_take] for key, values in probe_columns.items()},
        **{key: values[build_take] for key, values in build_columns.items()},
    }
