"""Vectorized execution engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from execution.operators import (
    aggregate_columns,
    filter_columns,
    materialize_column_batch,
    project_columns,
)
from planner.physical_plan import (
    PhysicalAggregateNode,
    PhysicalFilterNode,
    PhysicalJoinNode,
    PhysicalPlanNode,
    PhysicalProjectNode,
    PhysicalScanNode,
)
from storage.column_store import ColumnStore


class VectorizedExecutor:
    """Executes a physical plan in columnar batches."""

    def __init__(self, data_dir: str | Path) -> None:
        self.store = ColumnStore(data_dir)

    def execute(self, plan: PhysicalPlanNode) -> List[Dict[str, Any]]:
        columns = self._execute_node(plan)
        return self._materialize(columns)

    def _execute_node(self, node: PhysicalPlanNode) -> Dict[str, np.ndarray]:
        if isinstance(node, PhysicalScanNode):
            return dict(self.store.load_table(node.table))

        if isinstance(node, PhysicalFilterNode):
            input_columns = self._execute_node(node.children[0])
            return filter_columns(input_columns, node.predicates)

        if isinstance(node, PhysicalJoinNode):
            left_columns = self._execute_node(node.children[0])
            right_columns = self._execute_node(node.children[1])
            return self._nested_loop_join(left_columns, right_columns, node.condition)

        if isinstance(node, PhysicalAggregateNode):
            input_columns = self._execute_node(node.children[0])
            return aggregate_columns(input_columns, node.group_by, node.aggregates)

        if isinstance(node, PhysicalProjectNode):
            input_columns = self._execute_node(node.children[0])
            return project_columns(input_columns, node.columns)

        raise TypeError(f"Unsupported physical node type: {type(node).__name__}")

    def _nested_loop_join(
        self, left_columns: Dict[str, np.ndarray], right_columns: Dict[str, np.ndarray], condition: List[Any]
    ) -> Dict[str, np.ndarray]:
        left_key, operator, right_key = condition
        if operator != "=":
            raise ValueError("Only equality inner joins are supported in execution")

        left_rows = self._materialize(left_columns)
        right_rows = self._materialize(right_columns)
        joined_rows: List[Dict[str, Any]] = []
        for left_row in left_rows:
            for right_row in right_rows:
                if left_row[left_key] == right_row[right_key]:
                    joined_rows.append({**left_row, **right_row})

        if not joined_rows:
            combined_columns = list(left_columns.keys()) + list(right_columns.keys())
            return {column: np.array([]) for column in combined_columns}

        result: Dict[str, List[Any]] = {}
        for row in joined_rows:
            for key, value in row.items():
                result.setdefault(key, []).append(value)
        return {key: np.array(values) for key, values in result.items()}

    def _materialize(self, columns: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
        if not columns:
            return []
        row_count = len(next(iter(columns.values())))
        return materialize_column_batch(columns, 0, row_count)


def execute_vectorized_plan(plan: PhysicalPlanNode, data_dir: str | Path) -> List[Dict[str, Any]]:
    return VectorizedExecutor(data_dir).execute(plan)
