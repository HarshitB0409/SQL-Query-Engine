"""Rule-based and cost-based optimizer.

This stage implements a small but real optimizer:

- Predicate pushdown below joins when predicates touch a single table
- Basic selectivity estimation for filters
- Left-deep join reordering by estimated cardinality
- Cost estimation output and optimization logs
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from planner.logical_plan import (
    AggregateNode,
    FilterNode,
    JoinNode,
    LogicalPlanNode,
    ProjectNode,
    ScanNode,
)


DEFAULT_TABLE_CARDINALITY = 100_000
TABLE_CARDINALITY_HINTS = {
    "users": 100_000,
    "orders": 1_000_000,
    "payments": 500_000,
    "events": 5_000_000,
    "lineitem": 6_000_000,
}


@dataclass
class PlanEstimate:
    estimated_rows: int
    estimated_cost: float


@dataclass
class OptimizationResult:
    original_plan: LogicalPlanNode
    optimized_plan: LogicalPlanNode
    logs: List[str] = field(default_factory=list)
    cost_table: List[str] = field(default_factory=list)
    original_estimate: Optional[PlanEstimate] = None
    optimized_estimate: Optional[PlanEstimate] = None


class Optimizer:
    """Applies rule-based rewrites and basic cardinality-based costing."""

    def optimize(self, logical_plan: LogicalPlanNode) -> OptimizationResult:
        original_plan = deepcopy(logical_plan)
        optimized_plan = deepcopy(logical_plan)
        logs: List[str] = []

        optimized_plan = self._pushdown_predicates(optimized_plan, logs)
        optimized_plan = self._reorder_joins(optimized_plan, logs)

        original_estimate, original_cost_table = self._estimate_plan(original_plan)
        optimized_estimate, optimized_cost_table = self._estimate_plan(optimized_plan)

        logs.append(
            "Estimated plan cost changed from "
            f"{original_estimate.estimated_cost:.2f} to {optimized_estimate.estimated_cost:.2f}"
        )

        return OptimizationResult(
            original_plan=original_plan,
            optimized_plan=optimized_plan,
            logs=logs,
            cost_table=optimized_cost_table,
            original_estimate=original_estimate,
            optimized_estimate=optimized_estimate,
        )

    def _pushdown_predicates(
        self, node: LogicalPlanNode, logs: List[str]
    ) -> LogicalPlanNode:
        for index, child in enumerate(node.children):
            node.children[index] = self._pushdown_predicates(child, logs)

        if not isinstance(node, FilterNode) or not node.children:
            return node

        child = node.children[0]
        if not isinstance(child, JoinNode):
            return node

        left_child, right_child = child.children
        left_tables = self._collect_table_names(left_child)
        right_tables = self._collect_table_names(right_child)

        left_pushable: List[List[Any]] = []
        right_pushable: List[List[Any]] = []
        remaining: List[List[Any]] = []

        for predicate in node.predicates:
            referenced_tables = self._predicate_tables(predicate)
            if referenced_tables and referenced_tables.issubset(left_tables):
                left_pushable.append(predicate)
            elif referenced_tables and referenced_tables.issubset(right_tables):
                right_pushable.append(predicate)
            else:
                remaining.append(predicate)

        if left_pushable:
            left_child = FilterNode(predicates=left_pushable, children=[left_child])
            child.children[0] = left_child
            logs.append(
                "Predicate pushdown: moved "
                f"{self._format_predicates(left_pushable)} below join into left branch"
            )

        if right_pushable:
            right_child = FilterNode(predicates=right_pushable, children=[right_child])
            child.children[1] = right_child
            logs.append(
                "Predicate pushdown: moved "
                f"{self._format_predicates(right_pushable)} below join into right branch"
            )

        if remaining:
            node.predicates = remaining
            return node

        logs.append("Predicate pushdown: removed redundant join-level filter after pushdown")
        return child

    def _reorder_joins(self, node: LogicalPlanNode, logs: List[str]) -> LogicalPlanNode:
        for index, child in enumerate(node.children):
            node.children[index] = self._reorder_joins(child, logs)

        if not isinstance(node, JoinNode) or len(node.children) != 2:
            return node

        left_estimate, _ = self._estimate_plan(node.children[0])
        right_estimate, _ = self._estimate_plan(node.children[1])

        if right_estimate.estimated_rows < left_estimate.estimated_rows:
            node.children[0], node.children[1] = node.children[1], node.children[0]
            logs.append(
                "Join reordering: swapped join inputs so the smaller branch "
                f"({right_estimate.estimated_rows} rows) becomes the build/left side"
            )

        return node

    def _estimate_plan(self, node: LogicalPlanNode) -> Tuple[PlanEstimate, List[str]]:
        lines: List[str] = []
        estimate = self._estimate_node(node, lines, indent=0)
        return estimate, lines

    def _estimate_node(
        self, node: LogicalPlanNode, lines: List[str], indent: int
    ) -> PlanEstimate:
        if isinstance(node, ScanNode):
            rows = TABLE_CARDINALITY_HINTS.get(node.table.lower(), DEFAULT_TABLE_CARDINALITY)
            estimate = PlanEstimate(estimated_rows=rows, estimated_cost=float(rows))
        elif isinstance(node, FilterNode):
            child_estimate = self._estimate_node(node.children[0], lines, indent + 1)
            selectivity = self._combined_selectivity(node.predicates)
            rows = max(1, int(child_estimate.estimated_rows * selectivity))
            estimate = PlanEstimate(
                estimated_rows=rows,
                estimated_cost=child_estimate.estimated_cost + child_estimate.estimated_rows,
            )
        elif isinstance(node, JoinNode):
            left_estimate = self._estimate_node(node.children[0], lines, indent + 1)
            right_estimate = self._estimate_node(node.children[1], lines, indent + 1)
            join_selectivity = 0.1 if node.condition and node.condition[1] == "=" else 0.3
            rows = max(
                1,
                int(max(left_estimate.estimated_rows, right_estimate.estimated_rows) * join_selectivity),
            )
            estimate = PlanEstimate(
                estimated_rows=rows,
                estimated_cost=(
                    left_estimate.estimated_cost
                    + right_estimate.estimated_cost
                    + (left_estimate.estimated_rows * right_estimate.estimated_rows)
                ),
            )
        elif isinstance(node, AggregateNode):
            child_estimate = self._estimate_node(node.children[0], lines, indent + 1)
            if node.group_by:
                rows = max(1, int(child_estimate.estimated_rows * 0.1))
            else:
                rows = 1
            estimate = PlanEstimate(
                estimated_rows=rows,
                estimated_cost=child_estimate.estimated_cost + child_estimate.estimated_rows,
            )
        elif isinstance(node, ProjectNode):
            child_estimate = self._estimate_node(node.children[0], lines, indent + 1)
            estimate = PlanEstimate(
                estimated_rows=child_estimate.estimated_rows,
                estimated_cost=child_estimate.estimated_cost + (child_estimate.estimated_rows * 0.1),
            )
        else:
            child_estimates = [self._estimate_node(child, lines, indent + 1) for child in node.children]
            rows = child_estimates[0].estimated_rows if child_estimates else 0
            cost = sum(item.estimated_cost for item in child_estimates)
            estimate = PlanEstimate(estimated_rows=rows, estimated_cost=cost)

        lines.append(
            f"{'  ' * indent}{node.node_name}: rows={estimate.estimated_rows}, "
            f"cost={estimate.estimated_cost:.2f}"
        )
        return estimate

    def _combined_selectivity(self, predicates: List[List[Any]]) -> float:
        selectivity = 1.0
        for predicate in predicates:
            selectivity *= self._estimate_predicate_selectivity(predicate)
        return max(selectivity, 0.01)

    def _estimate_predicate_selectivity(self, predicate: List[Any]) -> float:
        _, operator, value = predicate
        if operator == "=":
            if isinstance(value, (int, float, str)):
                return 0.1
            return 0.2
        if operator in {">", "<", ">=", "<="}:
            return 0.3
        if operator == "!=":
            return 0.8
        return 0.5

    def _collect_table_names(self, node: LogicalPlanNode) -> set[str]:
        if isinstance(node, ScanNode):
            names = {node.table}
            if node.alias:
                names.add(node.alias)
            return {name.lower() for name in names}

        tables: set[str] = set()
        for child in node.children:
            tables.update(self._collect_table_names(child))
        return tables

    def _predicate_tables(self, predicate: List[Any]) -> set[str]:
        tables: set[str] = set()
        for value in (predicate[0], predicate[2]):
            if isinstance(value, str) and "." in value:
                tables.add(value.split(".", 1)[0].lower())
        return tables

    def _format_predicates(self, predicates: List[List[Any]]) -> str:
        return " AND ".join(f"{left} {op} {right}" for left, op, right in predicates)


def optimize_plan(logical_plan: LogicalPlanNode) -> OptimizationResult:
    return Optimizer().optimize(logical_plan)
