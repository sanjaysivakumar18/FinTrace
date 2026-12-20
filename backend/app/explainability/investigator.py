"""End-to-end transaction investigator combining ML, SHAP, graph evidence, and risk score."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import pandas as pd

from app.explainability.graph_explainer import GraphEvidenceLinker
from app.explainability.ml_explainer import MLTransactionExplainer
from app.explainability.models import (
    GraphEvidence,
    MLExplanation,
    RiskScoreBreakdown,
    TransactionInvestigation,
)
from app.explainability.risk_scoring import RiskScoringConfig, compute_composite_risk_score
from app.ml_engine.artifacts import ModelArtifactBundle, load_model_bundle
from app.ml_engine.predictor import FraudPredictor

DEFAULT_OUTPUT_DIR: Final[Path] = (
    Path(__file__).resolve().parents[3] / "data" / "explainability"
)


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024 * 1024), 2)
    return round(rss / 1024, 2)


def _build_human_explanation(
    tx_ref: str | None,
    ml_pred: dict[str, Any] | None,
    ml_expl: MLExplanation,
    graph_ev: GraphEvidence,
    risk: RiskScoreBreakdown,
) -> str:
    parts: list[str] = []
    label = f"Transaction {tx_ref}" if tx_ref else "Transaction"
    if risk.available:
        parts.append(
            f"{label} received an uncalibrated composite triage score of "
            f"{risk.combined_risk_score}/100 ({risk.risk_band} band; NOT a probability)."
        )
    else:
        parts.append(f"{label} has no composite risk score (no evidence available).")

    if ml_pred is not None:
        if ml_pred.get("is_calibrated") and ml_pred.get("fraud_probability") is not None:
            parts.append(
                f"ML ({ml_pred['model_name']}): calibrated probability "
                f"{ml_pred['fraud_probability']:.4f}, raw_score {ml_pred['raw_score']:.4f}, "
                f"flag={ml_pred['predicted_flag']}."
            )
        else:
            parts.append(
                f"ML ({ml_pred['model_name']}): uncalibrated raw_score "
                f"{ml_pred['raw_score']:.4f}, flag={ml_pred['predicted_flag']}."
            )
    else:
        parts.append("ML prediction unavailable.")

    if ml_expl.available and ml_expl.top_contributions:
        top_txt = ", ".join(
            f"{c.feature_name} ({c.direction}, {c.contribution:+.4f})"
            for c in ml_expl.top_contributions[:3]
        )
        parts.append(f"Top ML drivers ({ml_expl.method}): {top_txt}.")
    else:
        parts.append(f"ML explanation unavailable: {ml_expl.reason or 'unspecified'}.")

    if graph_ev.available:
        if graph_ev.indicators:
            names = sorted({str(i.get("indicator_name", "")) for i in graph_ev.indicators})
            parts.append(
                f"Graph evidence: {len(graph_ev.indicators)} indicator(s) "
                f"({', '.join(names)}), deduplicated heuristic score "
                f"{graph_ev.graph_heuristic_score:.4f}."
            )
        else:
            parts.append("Graph evidence checked: no matching indicators found.")
    else:
        parts.append(f"Graph evidence unavailable: {graph_ev.reason or 'unspecified'}.")

    return " ".join(parts)


class TransactionInvestigator:
    """Dataset-independent investigator combining ML, SHAP, graph evidence, and scoring."""

    def __init__(
        self,
        *,
        model_bundle: ModelArtifactBundle | None = None,
        graph_linker: GraphEvidenceLinker | None = None,
        background_df: pd.DataFrame | None = None,
        scoring_config: RiskScoringConfig | None = None,
    ) -> None:
        self.bundle = model_bundle
        self.predictor = FraudPredictor(model_bundle) if model_bundle is not None else None
        self.ml_explainer = MLTransactionExplainer(
            model_bundle, background_df=background_df
        )
        self.graph_linker = graph_linker or GraphEvidenceLinker(
            None, unavailable_reason="Graph evidence linker not configured."
        )
        self.scoring_config = scoring_config or RiskScoringConfig()
        self.scoring_config.validate()

    def investigate_frame(
        self,
        df: pd.DataFrame,
        *,
        top_k_features: int = 5,
        currency: str | None = None,
        amount_unit: str | None = None,
    ) -> tuple[list[TransactionInvestigation], list[str]]:
        """Produce structured explainable investigation records for every row in ``df``."""
        warnings: list[str] = []
        n = len(df)
        if n == 0:
            return [], warnings

        ml_preds: list[dict[str, Any] | None]
        if self.predictor is not None:
            preds, pred_warnings = self.predictor.predict(
                df, currency=currency, amount_unit=amount_unit
            )
            warnings.extend(pred_warnings)
            ml_preds = [p.to_dict() for p in preds]
            ml_expls = self.ml_explainer.explain_batch(df, top_k=top_k_features)
        else:
            ml_preds = [None] * n
            ml_expls = [
                MLExplanation(
                    available=False,
                    method="unavailable",
                    model_name="unavailable",
                    reason="No ML model bundle supplied.",
                )
                for _ in range(n)
            ]

        investigations: list[TransactionInvestigation] = []
        for idx in range(n):
            row = df.iloc[idx]
            tx_ref = (
                str(row["transaction_id"])
                if "transaction_id" in df.columns and pd.notna(row["transaction_id"])
                else (
                    f"row_{row['source_row_id']}"
                    if "source_row_id" in df.columns and pd.notna(row["source_row_id"])
                    else f"row_{idx}"
                )
            )
            orig_id = (
                str(row["origin_account_id"])
                if "origin_account_id" in df.columns and pd.notna(row["origin_account_id"])
                else None
            )
            dest_id = (
                str(row["destination_account_id"])
                if "destination_account_id" in df.columns
                and pd.notna(row["destination_account_id"])
                else None
            )

            graph_ev = self.graph_linker.link_transaction(
                origin_account_id=orig_id,
                destination_account_id=dest_id,
                transaction_ref=tx_ref,
            )
            risk = compute_composite_risk_score(
                ml_preds[idx], graph_ev, config=self.scoring_config
            )
            human_text = _build_human_explanation(
                tx_ref, ml_preds[idx], ml_expls[idx], graph_ev, risk
            )
            investigations.append(
                TransactionInvestigation(
                    transaction_ref=tx_ref,
                    origin_account_id=orig_id,
                    destination_account_id=dest_id,
                    ml_prediction=ml_preds[idx],
                    ml_explanation=ml_expls[idx],
                    graph_evidence=graph_ev,
                    risk_score=risk,
                    human_readable_explanation=human_text,
                )
            )

        return investigations, warnings


def run_bounded_investigation(
    *,
    model_dir: str | Path,
    graph_indicators_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    max_rows: int = 50,
    scan_pool_rows: int = 50_000,
    focus_flagged_first: bool = True,
) -> dict[str, Any]:
    """Run a fast bounded investigation experiment on a saved model bundle & dataset."""
    t0 = time.perf_counter()
    bundle = load_model_bundle(model_dir)
    parquet_path = Path(bundle.contract.source_features_parquet or "")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Features Parquet not found: {parquet_path}")

    import pyarrow.parquet as pq

    avail = set(pq.read_schema(parquet_path).names)
    read_cols = list(bundle.contract.feature_columns)
    for opt in (
        "source_row_id",
        "transaction_id",
        "origin_account_id",
        "destination_account_id",
    ):
        if opt in avail and opt not in read_cols:
            read_cols.append(opt)
    if bundle.contract.target_column and bundle.contract.target_column in avail:
        if bundle.contract.target_column not in read_cols:
            read_cols.append(bundle.contract.target_column)

    pool = pd.read_parquet(parquet_path, columns=read_cols).tail(scan_pool_rows).reset_index(drop=True)
    if focus_flagged_first and bundle.contract.target_column in pool.columns:
        pos = pool.loc[pool[bundle.contract.target_column] == 1]
        neg = pool.loc[pool[bundle.contract.target_column] == 0]
        n_pos = min(len(pos), max_rows // 2)
        n_neg = max(0, max_rows - n_pos)
        sample_df = pd.concat([pos.head(n_pos), neg.head(n_neg)], ignore_index=True)
    else:
        sample_df = pool.head(max_rows).copy()

    graph_linker = GraphEvidenceLinker.from_json(graph_indicators_path)
    investigator = TransactionInvestigator(
        model_bundle=bundle,
        graph_linker=graph_linker,
        background_df=pool.head(100),
    )
    records, warnings = investigator.investigate_frame(sample_df, top_k_features=5)

    slug = "".join(
        ch if ch.isalnum() or ch in {"_", "-"} else "_"
        for ch in bundle.contract.dataset_name.lower()
    )
    out = Path(output_dir) / slug
    out.mkdir(parents=True, exist_ok=True)

    records_path = out / "investigations.json"
    summary_path = out / "investigation_summary.json"
    records_path.write_text(
        json.dumps([r.to_dict() for r in records], indent=2), encoding="utf-8"
    )

    bands: dict[str, int] = {}
    ml_explained = 0
    graph_matched = 0
    for r in records:
        bands[r.risk_score.risk_band] = bands.get(r.risk_score.risk_band, 0) + 1
        if r.ml_explanation.available:
            ml_explained += 1
        if r.graph_evidence.indicators:
            graph_matched += 1

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": bundle.contract.dataset_name,
        "model_dir": str(Path(model_dir).resolve()),
        "model_name": bundle.model_name,
        "training_mode": bundle.mode,
        "scan_pool_rows": int(len(pool)),
        "investigated_rows": int(len(records)),
        "ml_explained_count": ml_explained,
        "graph_matched_count": graph_matched,
        "graph_evidence_available": graph_linker.available,
        "risk_band_counts": bands,
        "warnings": warnings,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": _peak_rss_mb(),
        "artifacts": {
            "investigations_json": str(records_path.resolve()),
            "summary_json": str(summary_path.resolve()),
        },
        "disclaimer": (
            "combined_risk_score (0-100) is an uncalibrated composite triage indicator. "
            "It is NOT a fraud probability."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run bounded Phase 5 explainability & transparent risk scoring."
    )
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--graph-indicators", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-rows", type=int, default=50)
    parser.add_argument("--scan-pool-rows", type=int, default=50_000)
    args = parser.parse_args(argv)

    try:
        summary = run_bounded_investigation(
            model_dir=args.model_dir,
            graph_indicators_path=args.graph_indicators,
            output_dir=args.output_dir,
            max_rows=args.max_rows,
            scan_pool_rows=args.scan_pool_rows,
        )
    except Exception as exc:  # pragma: no cover - defensive CLI reporting
        print(f"Investigation failed: {exc}", file=sys.stderr)
        return 1

    print("Phase 5 bounded investigation completed.")
    print(f"  Dataset:          {summary['dataset_name']} ({summary['model_name']})")
    print(f"  Investigated:     {summary['investigated_rows']} rows")
    print(f"  ML explained:     {summary['ml_explained_count']} rows")
    print(f"  Graph matched:    {summary['graph_matched_count']} rows")
    print(f"  Risk bands:       {summary['risk_band_counts']}")
    print(f"  Runtime (s):      {summary['runtime_seconds']}")
    print(f"  Peak RSS (MiB):   {summary['peak_rss_mb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

