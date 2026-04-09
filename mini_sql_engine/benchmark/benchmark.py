"""Lean benchmark runner for row vs vectorized execution."""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from execution.row_executor import execute_row_plan
from execution.vectorized_executor import execute_vectorized_plan
from optimizer.optimizer import optimize_plan
from parser.sql_parser import parse_sql
from planner.logical_plan import build_logical_plan
from planner.physical_plan import build_physical_plan


DATA_DIR = ENGINE_ROOT / "data"
RESULTS_PATH = ENGINE_ROOT / "benchmark" / "results.csv"
DATASET_SIZES = [10_000, 100_000, 1_000_000]
QUERIES = [
    "SELECT name FROM users WHERE age > 30",
    "SELECT users.name, orders.amount FROM users INNER JOIN orders ON users.id = orders.user_id WHERE users.age > 25",
    "SELECT country, COUNT(id), SUM(age) FROM users WHERE age > 20 GROUP BY country",
]
COUNTRIES = np.array(["IN", "US", "UK", "DE", "SG"])
COUNTRY_PROBS = np.array([0.32, 0.27, 0.16, 0.13, 0.12])


def generate_dataset(rows: int, output_path: str | Path) -> None:
    """Generate deterministic synthetic users and orders CSVs."""

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed=rows)
    user_ids = np.arange(1, rows + 1, dtype=np.int64)
    names = np.array([f"User{user_id:07d}" for user_id in user_ids], dtype=object)
    countries = rng.choice(COUNTRIES, size=rows, p=COUNTRY_PROBS)

    # Young-heavy distribution keeps scans large while making the join query
    # tractable with the current nested-loop executor.
    age_buckets = rng.choice([0, 1, 2, 3], size=rows, p=[0.50, 0.49, 0.007, 0.003])
    ages = np.empty(rows, dtype=np.int64)
    masks = {
        0: age_buckets == 0,
        1: age_buckets == 1,
        2: age_buckets == 2,
        3: age_buckets == 3,
    }
    ages[masks[0]] = rng.integers(18, 21, size=int(np.sum(masks[0])))
    ages[masks[1]] = rng.integers(21, 26, size=int(np.sum(masks[1])))
    ages[masks[2]] = rng.integers(26, 31, size=int(np.sum(masks[2])))
    ages[masks[3]] = rng.integers(31, 46, size=int(np.sum(masks[3])))

    users_path = output_dir / "users.csv"
    with users_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "name", "age", "country"])
        writer.writerows(zip(user_ids.tolist(), names.tolist(), ages.tolist(), countries.tolist()))

    orders_rows = max(1_000, rows // 1_000)
    order_ids = np.arange(1, orders_rows + 1, dtype=np.int64)
    qualifying_users = user_ids[ages > 25]
    if len(qualifying_users) == 0:
        qualifying_users = user_ids[:1]
    order_user_ids = rng.choice(qualifying_users, size=orders_rows, replace=True)
    amounts = np.rint(rng.gamma(shape=2.4, scale=55.0, size=orders_rows)).astype(np.int64)

    orders_path = output_dir / "orders.csv"
    with orders_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "user_id", "amount"])
        writer.writerows(zip(order_ids.tolist(), order_user_ids.tolist(), amounts.tolist()))


def run_benchmark() -> List[Dict[str, float]]:
    """Benchmark row and vectorized execution across dataset sizes."""

    results: List[Dict[str, float]] = []

    for rows in DATASET_SIZES:
        generate_dataset(rows, DATA_DIR)

        row_time = _run_mode("row")
        vector_time = _run_mode("vectorized")
        speedup = row_time / vector_time if vector_time else 0.0

        results.append(
            {
                "rows": rows,
                "row_time": row_time * 1000.0,
                "vector_time": vector_time * 1000.0,
                "speedup": speedup,
            }
        )

    _save_results(results, RESULTS_PATH)
    _print_results(results)
    return results


def _run_mode(mode: str) -> float:
    total_time = 0.0
    for query in QUERIES:
        parsed = parse_sql(query)
        logical_plan = build_logical_plan(parsed)
        optimized = optimize_plan(logical_plan)
        physical = build_physical_plan(optimized.optimized_plan, mode=mode)

        start = time.perf_counter()
        if mode == "row":
            execute_row_plan(physical.root, DATA_DIR)
        else:
            execute_vectorized_plan(physical.root, DATA_DIR)
        total_time += time.perf_counter() - start
    return total_time


def _save_results(results: List[Dict[str, float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["rows", "row_time", "vector_time", "speedup"])
        writer.writeheader()
        writer.writerows(results)


def _print_results(results: List[Dict[str, float]]) -> None:
    print("Rows | Row(ms) | Vector(ms) | Speedup")
    for result in results:
        print(
            f"{int(result['rows'])} | "
            f"{result['row_time']:.2f} | "
            f"{result['vector_time']:.2f} | "
            f"{result['speedup']:.2f}x"
        )


if __name__ == "__main__":
    run_benchmark()
