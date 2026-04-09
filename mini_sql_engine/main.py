"""CLI entrypoint for the mini SQL engine.

Current stages:
- Parse SQL into a structured representation
- Build and print the logical plan tree
- Optimize the logical plan and show cost estimates
- Build a physical plan for row or vectorized execution
- Execute the physical plan against CSV-backed storage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from execution.row_executor import execute_row_plan
from execution.vectorized_executor import execute_vectorized_plan
from optimizer.optimizer import optimize_plan
from parser.sql_parser import parse_sql
from planner.logical_plan import build_logical_plan, format_logical_plan
from planner.physical_plan import build_physical_plan, format_physical_plan


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mini SQL Query Engine")
    parser.add_argument("query", help='SQL query, for example: "SELECT name FROM users WHERE age > 25"')
    parser.add_argument(
        "--mode",
        choices=["row", "vectorized"],
        default="row",
        help="Physical planning mode",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the physical plan and print query results",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    parsed = parse_sql(args.query)
    logical_plan = build_logical_plan(parsed)
    optimization = optimize_plan(logical_plan)
    physical_plan = build_physical_plan(optimization.optimized_plan, mode=args.mode)
    results = None
    if args.execute:
        data_dir = Path(__file__).resolve().parent / "data"
        if args.mode == "row":
            results = execute_row_plan(physical_plan.root, data_dir)
        else:
            results = execute_vectorized_plan(physical_plan.root, data_dir)

    print("Parsed Query:")
    print(json.dumps(parsed, indent=2))
    print()
    print("Logical Plan (Pre-Optimization):")
    print(format_logical_plan(logical_plan))
    print()
    print("Optimization Logs:")
    for log in optimization.logs:
        print(f"- {log}")
    print()
    print("Optimized Logical Plan:")
    print(format_logical_plan(optimization.optimized_plan))
    print()
    print("Cost Estimates:")
    print(
        "Original plan: "
        f"rows={optimization.original_estimate.estimated_rows}, "
        f"cost={optimization.original_estimate.estimated_cost:.2f}"
    )
    print(
        "Optimized plan: "
        f"rows={optimization.optimized_estimate.estimated_rows}, "
        f"cost={optimization.optimized_estimate.estimated_cost:.2f}"
    )
    print()
    print("Optimized Plan Breakdown:")
    for line in optimization.cost_table:
        print(line)
    print()
    print(f"Physical Plan ({args.mode}):")
    print(format_physical_plan(physical_plan.root))
    print()
    print("Physical Planning Logs:")
    for log in physical_plan.planning_logs:
        print(f"- {log}")
    if results is not None:
        print()
        print("Execution Results:")
        print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
