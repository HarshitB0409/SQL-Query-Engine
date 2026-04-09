"""Physical plan builder and node definitions.

The physical planner maps optimized logical operators to concrete execution
strategies. This is where the engine chooses row-oriented versus vectorized
operators and specific algorithms such as nested-loop join or hash aggregate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from planner.logical_plan import (
    AggregateNode,
    FilterNode,
    JoinNode,
    LogicalPlanNode,
    ProjectNode,
    ScanNode,
)


@dataclass
class PhysicalPlanNode:
    """Base class for executable physical operators."""

    children: List["PhysicalPlanNode"] = field(default_factory=list)

    def details(self) -> str:
        return ""

    @property
    def node_name(self) -> str:
        return self.__class__.__name__.replace("Node", "")

    def format_tree(self, indent: int = 0) -> str:
        prefix = "  " * indent
        line = f"{prefix}{self.node_name}"
        details = self.details()
        if details:
            line = f"{line} [{details}]"

        rendered = [line]
        for child in self.children:
            rendered.append(child.format_tree(indent + 1))
        return "\n".join(rendered)


@dataclass
class PhysicalScanNode(PhysicalPlanNode):
    table: str = ""
    alias: str | None = None
    access_path: str = "full_scan"
    storage_layout: str = "row"
    batch_size: int = 1

    def details(self) -> str:
        parts = [
            f"table={self.table}",
            f"access={self.access_path}",
            f"storage={self.storage_layout}",
            f"batch_size={self.batch_size}",
        ]
        if self.alias:
            parts.insert(1, f"alias={self.alias}")
        return ", ".join(parts)


@dataclass
class PhysicalFilterNode(PhysicalPlanNode):
    predicates: List[List[Any]] = field(default_factory=list)
    execution_mode: str = "scalar"

    def details(self) -> str:
        predicate_text = " AND ".join(
            f"{left} {op} {right}" for left, op, right in self.predicates
        )
        return f"mode={self.execution_mode}, predicates={predicate_text}"


@dataclass
class PhysicalProjectNode(PhysicalPlanNode):
    columns: List[str] = field(default_factory=list)
    execution_mode: str = "scalar"

    def details(self) -> str:
        return f"mode={self.execution_mode}, columns={', '.join(self.columns)}"


@dataclass
class PhysicalJoinNode(PhysicalPlanNode):
    join_type: str = "inner"
    algorithm: str = "nested_loop"
    condition: List[Any] = field(default_factory=list)

    def details(self) -> str:
        left, op, right = self.condition
        return f"type={self.join_type}, algorithm={self.algorithm}, condition={left} {op} {right}"


@dataclass
class PhysicalAggregateNode(PhysicalPlanNode):
    group_by: List[str] = field(default_factory=list)
    aggregates: List[Dict[str, str]] = field(default_factory=list)
    algorithm: str = "hash"

    def details(self) -> str:
        group_text = ", ".join(self.group_by) if self.group_by else "<global>"
        aggregate_text = ", ".join(
            f"{agg['function']}({agg['column']})" for agg in self.aggregates
        )
        return f"algorithm={self.algorithm}, group_by={group_text}, aggregates={aggregate_text}"


@dataclass
class PhysicalPlanResult:
    mode: str
    root: PhysicalPlanNode
    planning_logs: List[str] = field(default_factory=list)


class PhysicalPlanner:
    """Converts an optimized logical plan into a backend-specific physical plan."""

    def build_plan(self, logical_plan: LogicalPlanNode, mode: str = "row") -> PhysicalPlanResult:
        normalized_mode = mode.lower()
        if normalized_mode not in {"row", "vectorized"}:
            raise ValueError("Physical planning mode must be 'row' or 'vectorized'")

        planning_logs: List[str] = [
            f"Physical planning mode selected: {normalized_mode}"
        ]
        root = self._build_node(logical_plan, normalized_mode, planning_logs)
        return PhysicalPlanResult(mode=normalized_mode, root=root, planning_logs=planning_logs)

    def _build_node(
        self, logical_node: LogicalPlanNode, mode: str, planning_logs: List[str]
    ) -> PhysicalPlanNode:
        if isinstance(logical_node, ScanNode):
            batch_size = 1 if mode == "row" else 2048
            storage_layout = "row" if mode == "row" else "columnar"
            planning_logs.append(
                f"Selected {'row-oriented' if mode == 'row' else 'columnar'} scan for table {logical_node.table}"
            )
            return PhysicalScanNode(
                table=logical_node.table,
                alias=logical_node.alias,
                access_path="full_scan",
                storage_layout=storage_layout,
                batch_size=batch_size,
            )

        child_nodes = [
            self._build_node(child, mode, planning_logs) for child in logical_node.children
        ]

        if isinstance(logical_node, FilterNode):
            execution_mode = "scalar" if mode == "row" else "vectorized_mask"
            planning_logs.append(
                "Selected "
                f"{execution_mode} filter for predicates {self._format_predicates(logical_node.predicates)}"
            )
            return PhysicalFilterNode(
                predicates=logical_node.predicates,
                execution_mode=execution_mode,
                children=child_nodes,
            )

        if isinstance(logical_node, ProjectNode):
            execution_mode = "scalar" if mode == "row" else "vectorized_projection"
            planning_logs.append(
                f"Selected {execution_mode} projection for columns {', '.join(logical_node.columns)}"
            )
            return PhysicalProjectNode(
                columns=logical_node.columns,
                execution_mode=execution_mode,
                children=child_nodes,
            )

        if isinstance(logical_node, JoinNode):
            planning_logs.append(
                "Selected nested-loop join for condition "
                f"{logical_node.condition[0]} {logical_node.condition[1]} {logical_node.condition[2]}"
            )
            return PhysicalJoinNode(
                join_type=logical_node.join_type,
                algorithm="nested_loop",
                condition=logical_node.condition,
                children=child_nodes,
            )

        if isinstance(logical_node, AggregateNode):
            algorithm = "hash" if logical_node.group_by else "scalar"
            planning_logs.append(
                f"Selected {algorithm} aggregate for group keys "
                f"{', '.join(logical_node.group_by) if logical_node.group_by else '<global>'}"
            )
            return PhysicalAggregateNode(
                group_by=logical_node.group_by,
                aggregates=logical_node.aggregates,
                algorithm=algorithm,
                children=child_nodes,
            )

        raise TypeError(f"Unsupported logical node type: {type(logical_node).__name__}")

    def _format_predicates(self, predicates: List[List[Any]]) -> str:
        return " AND ".join(f"{left} {op} {right}" for left, op, right in predicates)


def build_physical_plan(
    logical_plan: LogicalPlanNode, mode: str = "row"
) -> PhysicalPlanResult:
    return PhysicalPlanner().build_plan(logical_plan, mode=mode)


def format_physical_plan(plan: PhysicalPlanNode) -> str:
    return plan.format_tree()
