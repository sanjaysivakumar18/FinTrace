# FraudMind Graph Intelligence Engine (Phase 4)

The Graph Intelligence Engine (`backend/app/graph_engine/`) is a **dataset-independent**, memory-bounded relationship analysis layer operating strictly on FraudMind's canonical transaction schema. It is fully decoupled from `ml_engine` and never loads `fraud_label`, `rule_flag`, or post-transaction balance fields.

## Architecture & Modules

- `models.py`: `GraphConfig`, `GraphUnsupportedError`, `GraphIndicator`, `ConnectedGroupSummary`, `NeighborhoodSubgraph`, `GraphAnalysisResult`.
- `graph_builder.py`: capability guard (`check_graph_capability`), Parquet column projection, directed edge aggregation (`origin_account_id -> destination_account_id`), bounded `DirectedTransactionGraph`, and BFS ego-graph neighborhood extraction.
- `features.py`: vectorized account-level graph features computed across **all** valid transactions (even when the in-memory traversal graph is bounded).
- `patterns.py`: explainable, bounded heuristic pattern detectors (`potential_circular_flow`, `unusual_connected_group`, `high_frequency_transfers`, `unusually_high_volume`, `high_counterparty_connectivity`, `concentrated_transaction_flow`).
- `analyzer.py`: `GraphIntelligenceEngine` service interface and CLI runner saving Parquet/JSON outputs under `data/graph/<dataset>/` (git-ignored).

## Account-Level Features

| Feature | Meaning |
| --- | --- |
| `in_degree`, `out_degree`, `total_degree` | Incoming, outgoing, and total transaction counts. |
| `in_unique_counterparties`, `out_unique_counterparties`, `total_unique_counterparties` | Distinct incoming/outgoing counterparties (upper-bound sum across directions). |
| `incoming_total_amount`, `outgoing_total_amount`, `total_volume`, `net_flow` | Absolute monetary flows and net balance direction (preserves unit/currency metadata). |
| `in_out_amount_ratio` | `incoming / outgoing`, or `-1.0` sentinel when `outgoing == 0`. |
| `repeated_in_tx_count`, `repeated_out_tx_count`, `max_edge_repeat_count` | Repeat transfer intensity on directed account pairs. |
| `top_counterparty_share` | Largest single-edge share of account total volume (concentration). |
| `tx_frequency` | Transactions per observed active span (`time_step` or hours for timestamps; `1.0` fallback when untimed). |
| `connectivity_robust_zscore` | Median/MAD-based unusual counterparty connectivity score. |

## Explainable Risk Indicators (Heuristic Only)

Every `GraphIndicator` emits `indicator_name`, `account_id`, `evidence`, `transaction_refs`, `indicator_score` (`[0.0, 1.0]`), `score_type="uncalibrated_heuristic"`, and a human-readable `explanation`:

- `high_frequency_transfers`
- `unusually_high_volume`
- `high_counterparty_connectivity`
- `concentrated_transaction_flow`
- `potential_circular_flow` (bounded-depth iterative DFS, default `max_cycle_depth=4`, `max_cycles_found=50`)
- `unusual_connected_group` (iterative union-find over the bounded edge set)

> **Important:** Graph indicators do **not** label any account as fraudulent, and `indicator_score` is **not** a fraud probability.

## Scalability & Limitations

- Avoids loading millions of transactions into an unbounded NetworkX graph; aggregates edges via vectorized `pandas` groupby and keeps bounded adjacency dicts (`max_nodes=50_000`, `max_edges=100_000` by default).
- When `nodes_truncated` or `edges_truncated` is `True`, account-level features still cover the **entire** valid dataset, while cycle/group/neighborhood traversals cover the prioritized bounded subgraph (highest repeat count and volume first).
- Unsupported datasets lacking sufficient `origin_account_id` / `destination_account_id` coverage raise `GraphUnsupportedError` (respecting `DatasetCapabilities.can_run_graph_analysis`).
- **Known limitation:** High degree/volume/concentration indicators can flag legitimate payroll accounts, merchants, or payment hubs; always interpret indicators in domain context.

## Usage

```bash
cd backend
.venv/bin/python -m app.graph_engine.analyzer \
  --manifest ../data/processed/paysim_manifest.json \
  --max-nodes 50000 \
  --max-edges 100000 \
  --max-cycle-depth 4 \
  --max-cycles 50
```

