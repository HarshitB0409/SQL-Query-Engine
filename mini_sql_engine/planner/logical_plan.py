"""Logical plan builder and node definitions.

The logical planner turns parsed SQL into an operator tree that captures query
intent without committing to a specific execution strategy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


AGGREGATE_PATTERN = re.compile(
    r"^(COUNT|SUM)\s*\(\s*(\*|[a-zA-Z_][\w\.]*)\s*\)$",
    flags=re.IGNORECASE,
)


@dataclass
class LogicalPlanNode:
    """Base class for logical operators."""

    children: List["LogicalPlanNode"] = field(default_factory=list)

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
class ScanNode(LogicalPlanNode):
    table: str = ""
    alias: Optional[str] = None

    def details(self) -> str:
        if self.alias:
            return f"table={self.table}, alias={self.alias}"
        return f"table={self.table}"


@dataclass
class FilterNode(LogicalPlanNode):
    predicates: List[List[Any]] = field(default_factory=list)

    def details(self) -> str:
        formatted = [f"{left} {op} {right}" for left, op, right in self.predicates]
        return " AND ".join(formatted)


@dataclass
class JoinNode(LogicalPlanNode):
    join_type: str = "inner"
    condition: List[Any] = field(default_factory=list)

    def details(self) -> str:
        if not self.condition:
            return f"type={self.join_type}"
        left, op, right = self.condition
        return f"type={self.join_type}, condition={left} {op} {right}"


@dataclass
class AggregateNode(LogicalPlanNode):
    group_by: List[str] = field(default_factory=list)
    aggregates: List[Dict[str, str]] = field(default_factory=list)

    def details(self) -> str:
        aggregate_text = ", ".join(
            f"{agg['function']}({agg['column']})" for agg in self.aggregates
        )
        group_text = ", ".join(self.group_by) if self.group_by else "<global>"
        return f"group_by={group_text}, aggregates={aggregate_text}"


@dataclass
class ProjectNode(LogicalPlanNode):
    columns: List[str] = field(default_factory=list)

    def details(self) -> str:
        return ", ".join(self.columns)


class LogicalPlanner:
    """Builds a logical plan tree from parsed SQL."""

    def build_plan(self, parsed_query: Dict[str, Any]) -> LogicalPlanNode:
        root: LogicalPlanNode = ScanNode(
            table=parsed_query["from"]["table"],
            alias=parsed_query["from"].get("alias"),
        )

        for join in parsed_query.get("joins", []):
            right_scan = ScanNode(
                table=join["table"]["table"],
                alias=join["table"].get("alias"),
            )
            root = JoinNode(
                join_type=join["type"],
                condition=join["condition"],
                children=[root, right_scan],
            )

        predicates = self._normalize_predicates(parsed_query.get("where"))
        if predicates:
            root = FilterNode(predicates=predicates, children=[root])

        aggregate_expressions = self._extract_aggregates(parsed_query.get("select", []))
        group_by = parsed_query.get("group_by", [])
        if aggregate_expressions or group_by:
            root = AggregateNode(
                group_by=group_by,
                aggregates=aggregate_expressions,
                children=[root],
            )

        root = ProjectNode(columns=parsed_query.get("select", []), children=[root])
        return root

    def _normalize_predicates(self, where_clause: Any) -> List[List[Any]]:
        if not where_clause:
            return []
        if isinstance(where_clause, list) and len(where_clause) == 3 and not isinstance(
            where_clause[0], list
        ):
            return [where_clause]
        return where_clause

    def _extract_aggregates(self, select_list: List[str]) -> List[Dict[str, str]]:
        aggregates: List[Dict[str, str]] = []
        for expression in select_list:
            match = AGGREGATE_PATTERN.match(expression)
            if not match:
                continue
            function_name, column = match.groups()
            aggregates.append(
                {"function": function_name.upper(), "column": column}
            )
        return aggregates


def build_logical_plan(parsed_query: Dict[str, Any]) -> LogicalPlanNode:
    return LogicalPlanner().build_plan(parsed_query)


def format_logical_plan(plan: LogicalPlanNode) -> str:
    return plan.format_tree()
