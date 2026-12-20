# FraudMind Feature Documentation (Dataset-Independent Canonical Layer & PaySim)

FraudMind uses a **Dataset Adaptability Layer** so the core pipeline is not hardcoded to PaySim. Source-specific column names, units, transaction categories, and account-type rules live exclusively inside `backend/app/data_processing/adapters/` or explicit confirmed JSON mapping files.

## 1. Canonical Transaction Schema (`canonical_schema.py`)

Only `amount` is required; all other fields are optional and tracked dynamically via `DatasetCapabilities`.

| Canonical Field | Type | Required | Policy |
| --- | --- | --- | --- |
| `source_row_id` | `int64` | Auto | Deterministic original row order for auditing and tie-breaking. |
| `amount` | `float64` | **Yes** | Negative amounts rejected by default; set `"allow_negative_amount": true` in mapping config to preserve legitimate refunds, reversals, and adjustments. |
| `transaction_id` | `string` | Optional | Retained as identifier only (never enters `X`). |
| `timestamp` | `datetime64[ns, UTC]` | Optional | Real wall-clock timestamp when available. |
| `time_step` | `float64` | Optional | Relative numeric time paired with `time_unit` (`second`, `minute`, `hour`, `day`, `none`). |
| `currency` | `string` | Optional | Preserved alongside `default_currency` and `amount_unit` metadata; **never** assume amounts across datasets share the same currency or scale. |
| `transaction_type` | `string` / `category` | Optional | Allowed categories are defined by the adapter, never globally hardcoded. |
| `origin_account_id`, `destination_account_id` | `string` | Optional | Retained as identifiers; drive optional history and graph eligibility. |
| `origin_account_type`, `destination_account_type` | `string` | Optional | Populated by dataset adapters (e.g., PaySim `C*`→`customer`, `M*`→`merchant`). |
| `origin_balance_before`, `destination_balance_before` | `float64` | Optional | Pre-transaction balances allowed for feature engineering. |
| `post_tx_origin_balance`, `post_tx_destination_balance` | `float64` | Optional | **Quarantined:** post-transaction state excluded from predictive features. |
| `rule_flag` | `int8` | Optional | **Quarantined:** legacy/rule-based alert excluded from predictive features. |
| `fraud_label` | `int8` (`0`/`1`) | Optional | Target label (`y`); absent in unlabeled datasets. |
| `ext_<col>` | varied | Optional | Only explicitly allow-listed dataset-specific features from `explicit_extra_features`. |

## 2. Explicit Mapping Confirmation Policy

- Running `python -m app.data_processing.pipeline --raw-path <file> --inspect-only` profiles columns, dtypes, null rates, cardinality, and potential fraud labels, emitting heuristic suggestions strictly marked `suggested_unconfirmed` and reporting ambiguous matches in `conflicts_requiring_confirmation`.
- **The pipeline never silently guesses column semantics.** Execution requires either a registered adapter (`--adapter paysim`) or a JSON mapping config (`--mapping <file>.json`) with `"confirmed": true`.
- Reference template: `backend/app/data_processing/configs/generic_mapping.example.json` (stdlib `json`, zero extra dependencies).

## 3. Capabilities & Analysis Modes (`DatasetCapabilities`)

Every pipeline run emits explicit capabilities into its manifest:

- **`can_run_profiling`**: `True` when the dataset has at least one row.
- **`can_run_supervised_fraud_detection`**: `True` only when `fraud_label` exists and contains both binary classes `{0, 1}`.
- **`can_run_unlabeled_anomaly_detection`**: `True` when rows and at least one non-quarantined numeric signal exist (applies to unlabeled datasets where `build_canonical_feature_matrix()` returns `(X, None)`).
- **`can_run_graph_analysis`**: `True` only when **both** `origin_account_id` and `destination_account_id` exist and each meets `min_graph_id_coverage` (configurable; default `0.50` = 50%). Actual `origin_account_coverage` and `destination_account_coverage` are always reported.
- **`recommended_mode`**: `supervised_fraud_detection`, `unlabeled_anomaly_detection`, or `profiling_only`.

## 4. Quarantined / Excluded Columns

By default, the following never enter predictive matrix `X`:
- `fraud_label` (target)
- `rule_flag` (e.g., PaySim `isFlaggedFraud`)
- `post_tx_origin_balance` (e.g., PaySim `newbalanceOrig`)
- `post_tx_destination_balance` (e.g., PaySim `newbalanceDest`)
- Any unmapped column placed in `explicit_leakage_exclusions` (stored as `quarantined_*`)
- Identifiers (`transaction_id`, `origin_account_id`, `destination_account_id`), `source_row_id`, raw `timestamp`, `currency`, `transaction_type`, and `*_account_type`.

## 5. Amount Sign, Currency & Scale Notes

- Canonical amount features include `abs_amount`, `signed_log1p_amount` (`sign(x) * log1p(|x|)` — safe for negative refunds/reversals), `is_zero_amount`, and `is_negative_amount`.
- `amount_unit` (e.g., `major_unit`, `minor_unit`, `local_currency_unspecified`) and `default_currency` / `currency` are preserved in manifests. Never pool or compare raw amounts across datasets with different currencies or units without explicit conversion.

## 6. Handling Same-Time-Step Ordering & Temporal Splits (PaySim & General)

- When `timestamp` exists, rows sort stably by `["timestamp", "source_row_id"]`.
- When only `time_step` exists (e.g., PaySim hourly `step` with no sub-hour timestamps), original row order (`source_row_id`) is the deterministic intra-step tie-breaker, and `*_same_time_as_prev` flags mark collisions.
- Every account-history feature (`*_prior_tx_count`, `*_prior_total_amount`, `*_has_prior_tx`, `*_time_since_prev_tx`) uses strictly earlier rows only.
- **Splitting strategy for Phase 3+:** Do **not** use random `train_test_split` on temporally ordered transactions — random splitting leaks future account behavior and splits multi-step fraud bursts across train/test. Use chronological splits on `timestamp` or `time_step` keeping each time unit intact within a single split.
