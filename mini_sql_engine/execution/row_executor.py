"""Row-oriented execution engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from execution.operators import aggregate_rows, project_rows, row_matches_predicates
from planner.physical_plan import (
    PhysicalAggregateNode,
    PhysicalFilterNode,
    PhysicalJoinNode,
    PhysicalPlanNode,
    PhysicalProjectNode,
    PhysicalScanNode,
)
from storage.row_store import RowStore


class RowExecutor:
    """Executes a physical plan using row-at-a-time processing."""

    def __init__(self, data_dir: str | Path) -> None:
        self.store = RowStore(data_dir)

    def execute(self, plan: PhysicalPlanNode) -> List[Dict[str, Any]]:
        return self._execute_node(plan)

    def _execute_node(self, node: PhysicalPlanNode) -> List[Dict[str, Any]]:
        if isinstance(node, PhysicalScanNode):
            return list(self.store.load_table(node.table))

        if isinstance(node, PhysicalFilterNode):
            input_rows = self._execute_node(node.children[0])
            return [row for row in input_rows if row_matches_predicates(row, node.predicates)]

        if isinstance(node, PhysicalJoinNode):
            left_rows = self._execute_node(node.children[0])
            right_rows = self._execute_node(node.children[1])
            return self._nested_loop_join(left_rows, right_rows, node.condition)

        if isinstance(node, PhysicalAggregateNode):
            input_rows = self._execute_node(node.children[0])
            return aggregate_rows(input_rows, node.group_by, node.aggregates)

        if isinstance(node, PhysicalProjectNode):
            input_rows = self._execute_node(node.children[0])
            return project_rows(input_rows, node.columns)

        raise TypeError(f"Unsupported physical node type: {type(node).__name__}")

    def _nested_loop_join(
        self, left_rows: List[Dict[str, Any]], right_rows: List[Dict[str, Any]], condition: List[Any]
    ) -> List[Dict[str, Any]]:
        left_key, operator, right_key = condition
        if operator != "=":
            raise ValueError("Only equality inner joins are supported in execution")

        joined_rows: List[Dict[str, Any]] = []
        for left_row in left_rows:
            left_value = left_row[left_key]
            for right_row in right_rows:
                if left_value == right_row[right_key]:
                    joined_rows.append({**left_row, **right_row})
        return joined_rows


def execute_row_plan(plan: PhysicalPlanNode, data_dir: str | Path) -> List[Dict[str, Any]]:
    return RowExecutor(data_dir).execute(plan)
