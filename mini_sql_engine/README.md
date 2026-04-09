# Mini SQL Engine

This repository builds a modular SQL query engine in stages, following the
pipeline below:

`SQL Query -> Parser -> Logical Plan -> Optimizer -> Physical Plan -> Execution -> Result`

## Current Stage

Stage 6 is implemented:

- Project structure created
- Lightweight SQL parser implemented
- Logical planner implemented
- Rule-based and cost-based optimizer implemented
- Physical planner implemented for row and vectorized backends
- Row and vectorized execution engines implemented
- CSV-backed row store and column store implemented
- Lean benchmarking pipeline implemented
- CLI can execute queries with `--execute`
- Benchmark CLI available via `python mini_sql_engine/benchmark/benchmark.py`
- Sample `users.csv` and `orders.csv` added

## Implemented Query Support

The parser, planner, optimizer, physical planner, and execution engine currently support:

- `SELECT`
- `FROM`
- `INNER JOIN ... ON ...`
- `WHERE` with `AND`-connected predicates
- `GROUP BY`

Example:

```bash
python mini_sql_engine/main.py "SELECT name FROM users WHERE age > 25"
```

Example output:

```json
{
  "select": [
    "name"
  ],
  "from": {
    "table": "users",
    "alias": null
  },
  "joins": [],
  "where": [
    "age",
    ">",
    25
  ],
  "group_by": []
}
```

Logical plan output:

```text
Project [name]
  Filter [age > 25]
    Scan [table=users]
```

Optimizer features:

- Predicate pushdown below joins when predicates reference a single table
- Selectivity estimation using simple heuristics
- Join input reordering using estimated branch cardinality
- Explain-style logs and estimated cost output

Example optimization output:

```text
Optimization Logs:
- Predicate pushdown: moved users.age >= 30 below join into left branch
- Join reordering: swapped join inputs so the smaller branch (100000 rows) becomes the build/left side
- Estimated plan cost changed from 1001200000.00 to 301200000.00
```

Physical planner features:

- Row mode maps scans to row storage and scalar operators
- Vectorized mode maps scans to columnar storage and batch-oriented operators
- Join uses nested-loop for now
- Aggregation uses hash aggregate for grouped queries

Example:

```bash
python mini_sql_engine/main.py --mode=vectorized "SELECT country, COUNT(id) FROM users WHERE age > 20 GROUP BY country"
```

Example physical plan:

```text
Physical Plan (vectorized):
PhysicalProject [mode=vectorized_projection, columns=country, COUNT(id)]
  PhysicalAggregate [algorithm=hash, group_by=country, aggregates=COUNT(id)]
    PhysicalFilter [mode=vectorized_mask, predicates=age > 20]
      PhysicalScan [table=users, access=full_scan, storage=columnar, batch_size=2048]
```

Execution example:

```bash
python mini_sql_engine/main.py --mode=row --execute "SELECT name FROM users WHERE age > 30"
```

Current execution support:

- Row executor over `list[dict]`
- Vectorized executor over `dict[str, numpy.ndarray]`
- `SELECT`, `WHERE`, `INNER JOIN`, `GROUP BY`, `COUNT`, `SUM`
- CSV table loading from `mini_sql_engine/data/<table>.csv`

## Benchmark Results

Run:

```bash
python mini_sql_engine/benchmark/benchmark.py
```

Results are also saved to `mini_sql_engine/benchmark/results.csv`.

| Rows | Row (ms) | Vectorized (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 10,000 | 254.45 | 159.11 | 1.60x |
| 100,000 | 3137.18 | 1812.64 | 1.73x |
| 1,000,000 | 23654.26 | 17585.08 | 1.35x |

The benchmark runs these queries for each dataset size:

- `SELECT name FROM users WHERE age > 30`
- `SELECT users.name, orders.amount FROM users INNER JOIN orders ON users.id = orders.user_id WHERE users.age > 25`
- `SELECT country, COUNT(id), SUM(age) FROM users WHERE age > 20 GROUP BY country`

## Observations

- Vectorized execution is faster because it applies filters and projections over batches of column data instead of Python row-by-row loops.
- Predicate pushdown reduces scanned join input by moving `users.age` filters below the join.
- Join reordering improves the plan shape by placing the smaller side first before execution.

## System Highlights

- Full pipeline: parser -> logical plan -> optimizer -> physical plan -> execution
- Cost-based optimizer with predicate pushdown and join reordering
- Dual execution engine with row and vectorized backends

## Next Improvements

1. Replace nested-loop join with hash join for more realistic large-table join performance
2. Add physical cost modeling that distinguishes row and vectorized operator costs
3. Add charts and repeated benchmark runs for more stable performance reporting
