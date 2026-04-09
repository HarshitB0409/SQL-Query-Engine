"""Vectorized execution engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from execution.operators import (
    aggregate_columns,
    filter_columns,
    hash_join_columns,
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

    DEFAULT_BATCH_SIZE = 8192

    def __init__(self, data_dir: str | Path) -> None:
        self.store = ColumnStore(data_dir)

    def execute(self, plan: PhysicalPlanNode) -> List[Dict[str, Any]]:
        columns = self._execute_node(plan)
        return self._materialize(columns)

    def _execute_node(self, node: PhysicalPlanNode) -> Dict[str, np.ndarray]:
        if isinstance(node, PhysicalScanNode):
            return self.store.load_table(node.table)

        if isinstance(node, PhysicalFilterNode):
            input_columns = self._execute_node(node.children[0])
            return filter_columns(input_columns, node.predicates)

        if isinstance(node, PhysicalJoinNode):
            left_columns = self._execute_node(node.children[0])
            right_columns = self._execute_node(node.children[1])
            return hash_join_columns(left_columns, right_columns, node.condition)

        if isinstance(node, PhysicalAggregateNode):
            input_columns = self._execute_node(node.children[0])
            return aggregate_columns(input_columns, node.group_by, node.aggregates)

        if isinstance(node, PhysicalProjectNode):
            input_columns = self._execute_node(node.children[0])
            return project_columns(input_columns, node.columns)

        raise TypeError(f"Unsupported physical node type: {type(node).__name__}")

    def _materialize(self, columns: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
        if not columns:
            return []
        row_count = len(next(iter(columns.values())))
        batch_size = max(self.DEFAULT_BATCH_SIZE, 0)
        rows: List[Dict[str, Any]] = []
        for start in range(0, row_count, batch_size):
            end = min(start + batch_size, row_count)
            rows.extend(materialize_column_batch(columns, start, end))
        return rows


def execute_vectorized_plan(plan: PhysicalPlanNode, data_dir: str | Path) -> List[Dict[str, Any]]:
    return VectorizedExecutor(data_dir).execute(plan)
