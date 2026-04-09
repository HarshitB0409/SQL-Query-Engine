# Mini SQL Query Engine

A modular SQL query engine built from scratch to demonstrate core **database systems concepts** including query parsing, logical/physical planning, cost-based optimization, and execution.

Pipeline:
SQL Query → Parser → Logical Plan → Optimizer → Physical Plan → Execution → Result

---

## 🚀 Overview

This project implements a simplified but **architecturally correct query engine**, inspired by modern analytical systems (e.g., DuckDB, Spark SQL).

Key highlights:
- End-to-end query execution pipeline
- Cost-based optimization (predicate pushdown + join reordering)
- Dual execution engine (row-based and vectorized)
- Columnar in-memory storage
- Benchmarking across multiple dataset sizes

---

## ⚙️ Features

### Query Support
- SELECT
- FROM
- INNER JOIN ... ON ...
- WHERE (AND predicates)
- GROUP BY
- Aggregations: COUNT, SUM

---

### Execution Modes

| Mode | Description |
|------|------------|
| Row-based | Processes one row at a time using Python objects |
| Vectorized | Processes column batches using NumPy for improved performance |

---

## 🧠 Architecture

### Logical Plan Example

Project [name]  
  Filter [age > 25]  
    Scan [table=users]  

---

### Optimizer Features
- Predicate pushdown below joins
- Selectivity estimation (heuristic-based)
- Join input reordering based on estimated cardinality
- Cost estimation with explain-style logs

Example:

Predicate pushdown: moved users.age >= 30 below join  
Join reordering: swapped join inputs (smaller branch first)  
Cost reduced from 1001200000 → 301200000  

---

### Physical Plan Example (Vectorized)

PhysicalProject  
  PhysicalAggregate (hash)  
    PhysicalFilter (vectorized_mask)  
      PhysicalScan (columnar, batch_size=8192)  

---

## 🛠️ Execution

Run queries:

python mini_sql_engine/main.py --mode=row --execute "SELECT name FROM users WHERE age > 30"

python mini_sql_engine/main.py --mode=vectorized --execute "SELECT country, COUNT(id) FROM users WHERE age > 20 GROUP BY country"

---

## 📊 Benchmarking

Run:

python mini_sql_engine/benchmark/benchmark.py

Results are saved to:
mini_sql_engine/benchmark/results.csv

### Results

| Rows | Row (ms) | Vectorized (ms) | Speedup |
|------|--------:|----------------:|--------:|
| 10,000 | 258.30 | 174.70 | 1.48x |
| 100,000 | 2261.44 | 1612.00 | 1.40x |
| 1,000,000 | 22213.32 | 16374.40 | 1.36x |

---

## 📈 Performance Analysis

- Vectorized execution improves performance by processing batches of columnar data, reducing Python interpreter overhead.
- Predicate pushdown reduces data processed early, improving execution efficiency.
- Join reordering improves intermediate result sizes and execution cost.
- Introducing hash join improves asymptotic complexity (O(n) vs O(n²)) and reduces absolute execution time.

### Why Speedup is Moderate

- After introducing hash join, both row-based and vectorized execution became faster, reducing relative speedup.
- Python-level overhead (object handling, function calls) limits gains compared to native query engines.
- Materialization (column → row conversion) adds additional cost.

---

## 🧩 System Design Highlights

- Full query pipeline:
  Parser → Logical Plan → Optimizer → Physical Plan → Execution
- Cost-based optimization with plan transformation
- Columnar storage enabling vectorized execution
- Modular operator-based execution engine

---

## ⚠️ Limitations & Future Work

- Python execution limits performance compared to native systems  
- No indexing or caching  
- Simplified cost model  

### Potential Improvements
- Further join optimizations  
- Parallel execution and pipelining  
- Index structures for faster filtering  
- Native (C/C++/Rust) execution backend for higher performance  

---

## 📂 Project Structure

mini_sql_engine/  
├── parser/  
├── planner/  
├── optimizer/  
├── execution/  
├── storage/  
├── benchmark/  
├── data/  
└── main.py  

---

## 🧠 Key Learnings

- Separation of logical and physical planning is critical in query engines  
- Optimization decisions significantly impact execution cost  
- Vectorized execution provides measurable performance gains  
- Join strategy dominates performance in analytical workloads  
- Improving baseline algorithms can reduce relative speedup while improving absolute performance  

---

## 🏁 Status

✔ Fully functional end-to-end query engine  
✔ Supports analytical queries with optimization and benchmarking  
✔ Demonstrates core database internals concepts  

---

## ⭐ Summary

This project showcases:
- Systems design thinking  
- Database internals understanding  
- Performance-aware engineering  

It is a learning-focused yet production-inspired implementation of a modern SQL query engine.