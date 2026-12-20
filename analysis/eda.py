"""Reproducible, dataset-independent exploratory data analysis (EDA) script.

Run from the repository root (after placing a real dataset on disk):
    # Default PaySim mode (once data/raw/PS_20174392719_1491204439457_log.csv exists):
    backend/.venv/bin/python analysis/eda.py

    # Custom dataset with explicit confirmed JSON mapping config:
    backend/.venv/bin/python analysis/eda.py --raw-path data/raw/custom.csv --mapping mapping.json

If the dataset file is absent, this script exits clearly with status code 2 and does NOT
generate placeholder statistics, fake findings, or charts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.data_processing.adapters.generic import GenericConfigAdapter  # noqa: E402
from app.data_processing.adapters.registry import (  # noqa: E402
    get_adapter,
    list_registered_adapters,
)
from app.data_processing.data_validation import validate_canonical  # noqa: E402
from app.data_processing.dataset_loader import (  # noqa: E402
    DEFAULT_RAW_DATASET_PATH,
    DatasetNotFoundError,
    ensure_dataset_exists,
    load_tabular_file,
)
from app.data_processing.mapping_config import load_mapping_config  # noqa: E402

DEFAULT_CHARTS_DIR = REPO_ROOT / "analysis" / "charts"
DEFAULT_SUMMARY_PATH = REPO_ROOT / "analysis" / "eda_summary.json"


def _configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    return plt


def _plot_class_imbalance(plt, df, out_dir: Path, dataset_name: str) -> None:
    counts = df["fraud_label"].value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    labels = ["Legitimate (0)", "Fraud (1)"]
    values = [int(counts[0]), int(counts[1])]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, values, color=["#2563eb", "#dc2626"], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Transaction count (log scale)")
    ax.set_title(f"{dataset_name}: Class Distribution (Log Scale)")

    for bar, val in zip(bars, values):
        pct = (val / total * 100.0) if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            max(val, 1) * 1.15,
            f"{val:,} ({pct:.4f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_dir / "01_class_imbalance_log.png")
    plt.close(fig)


def _plot_type_volume_and_fraud_rate(
    plt, df, out_dir: Path, dataset_name: str, has_label: bool
) -> None:
    if has_label:
        grouped = df.groupby("transaction_type", observed=True)["fraud_label"].agg(
            ["count", "sum"]
        )
        grouped["fraud_rate_pct"] = (grouped["sum"] / grouped["count"]) * 100.0
        grouped = grouped.sort_values("count", ascending=False)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        ax1.bar(grouped.index.astype(str), grouped["count"], color="#334155")
        ax1.set_yscale("log")
        ax1.set_title(f"{dataset_name}: Volume by Type (Log Scale)")
        ax1.set_ylabel("Count (log scale)")
        ax1.tick_params(axis="x", rotation=25)

        ax2.bar(grouped.index.astype(str), grouped["fraud_rate_pct"], color="#dc2626")
        ax2.set_title(f"{dataset_name}: Fraud Rate by Type (%)")
        ax2.set_ylabel("Fraud rate (%)")
        ax2.tick_params(axis="x", rotation=25)
        for idx, rate in enumerate(grouped["fraud_rate_pct"]):
            ax2.text(
                idx,
                rate + max(grouped["fraud_rate_pct"].max() * 0.02, 0.01),
                f"{rate:.3f}%",
                ha="center",
                fontsize=8,
            )
    else:
        counts = df["transaction_type"].value_counts()
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.bar(counts.index.astype(str), counts.values, color="#334155")
        ax.set_yscale("log")
        ax.set_title(f"{dataset_name}: Volume by Type (Unlabeled, Log Scale)")
        ax.set_ylabel("Count (log scale)")
        ax.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    fig.savefig(out_dir / "02_type_volume.png")
    plt.close(fig)


def _plot_amount_distribution(
    plt, df, out_dir: Path, dataset_name: str, has_label: bool, amount_unit: str
) -> None:
    import numpy as np

    signed_log = np.sign(df["amount"]) * np.log1p(np.abs(df["amount"]))
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bins = np.linspace(float(signed_log.min()), float(signed_log.max() if signed_log.max() > signed_log.min() else signed_log.min() + 1), 60)

    if has_label:
        legit = signed_log[df["fraud_label"] == 0]
        fraud = signed_log[df["fraud_label"] == 1]
        if len(legit):
            ax.hist(legit, bins=bins, density=True, alpha=0.5, color="#2563eb", label=f"Legitimate (n={len(legit):,})")
        if len(fraud):
            ax.hist(fraud, bins=bins, density=True, alpha=0.55, color="#dc2626", label=f"Fraud (n={len(fraud):,})")
        ax.legend()
    else:
        ax.hist(signed_log, bins=bins, density=True, alpha=0.65, color="#334155")

    ax.set_xlabel(f"sign(amount) * log1p(|amount|)  [unit: {amount_unit}]")
    ax.set_ylabel("Normalized density")
    ax.set_title(f"{dataset_name}: Signed Log Amount Distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "03_amount_distribution_density.png")
    plt.close(fig)


def _plot_balance_leakage_diagnostic(plt, df, out_dir: Path, dataset_name: str) -> None:
    orig_delta_error = (
        df["origin_balance_before"] - df["amount"] - df["post_tx_origin_balance"]
    ).abs()
    summary = (
        df.assign(exact_orig_balance_match=orig_delta_error < 1e-6)
        .groupby("fraud_label")["exact_orig_balance_match"]
        .mean()
        .reindex([0, 1], fill_value=0.0)
        * 100.0
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    labels = ["Legitimate (0)", "Fraud (1)"]
    vals = [float(summary[0]), float(summary[1])]
    bars = ax.bar(labels, vals, color=["#2563eb", "#dc2626"], width=0.55)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Rows matching before - amount == post (%)")
    ax.set_title(f"{dataset_name}: EDA Leakage Audit (Origin Balance Equation)")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, f"{val:.2f}%", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "04_balance_leakage_diagnostic.png")
    plt.close(fig)


def run_eda(
    raw_path: Path = DEFAULT_RAW_DATASET_PATH,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
    *,
    adapter_name: str | None = "paysim",
    mapping_config_path: Path | None = None,
    nrows: int | None = None,
) -> dict:
    """Compute real EDA summary statistics and capability-aware charts."""
    hint = (
        "paysim"
        if mapping_config_path is None and (adapter_name or "paysim").strip().lower() == "paysim"
        else None
    )
    ensure_dataset_exists(raw_path, dataset_hint=hint)
    raw_df = load_tabular_file(raw_path, nrows=nrows)

    if mapping_config_path is not None:
        adapter = GenericConfigAdapter(load_mapping_config(mapping_config_path))
    else:
        adapter = get_adapter(adapter_name or "paysim")

    canonical_ds = adapter.adapt(raw_df, source_path=str(raw_path.resolve()))
    validation = validate_canonical(canonical_ds)
    df = canonical_ds.df
    caps = canonical_ds.capabilities

    total_rows = int(len(df))
    fraud_rows = int((df["fraud_label"] == 1).sum()) if caps.has_fraud_label else None
    rule_flag_rows = int((df["rule_flag"] == 1).sum()) if "rule_flag" in df.columns else None

    summary: dict = {
        "dataset_name": caps.dataset_name,
        "adapter_name": caps.adapter_name,
        "raw_dataset_path": str(raw_path.resolve()),
        "sampled_nrows": nrows,
        "total_rows": total_rows,
        "capabilities": caps.to_dict(),
        "fraud_rows": fraud_rows,
        "fraud_rate_pct": (
            round((fraud_rows / total_rows * 100.0) if total_rows else 0.0, 6)
            if fraud_rows is not None
            else None
        ),
        "rule_flag_rows": rule_flag_rows,
        "amount_unit": caps.amount_unit,
        "default_currency": caps.default_currency,
        "amount_summary": {
            "min": float(df["amount"].min()) if total_rows else None,
            "median": float(df["amount"].median()) if total_rows else None,
            "p95": float(df["amount"].quantile(0.95)) if total_rows else None,
            "max": float(df["amount"].max()) if total_rows else None,
        },
        "validation_report": validation.to_dict(),
    }

    charts_dir.mkdir(parents=True, exist_ok=True)
    plt = _configure_matplotlib()

    if caps.can_run_supervised_fraud_detection:
        _plot_class_imbalance(plt, df, charts_dir, caps.dataset_name)
    if caps.has_transaction_type:
        _plot_type_volume_and_fraud_rate(
            plt, df, charts_dir, caps.dataset_name, caps.can_run_supervised_fraud_detection
        )
    if total_rows > 0:
        _plot_amount_distribution(
            plt,
            df,
            charts_dir,
            caps.dataset_name,
            caps.can_run_supervised_fraud_detection,
            caps.amount_unit,
        )
    if (
        caps.can_run_supervised_fraud_detection
        and "origin_balance_before" in df.columns
        and "post_tx_origin_balance" in df.columns
    ):
        _plot_balance_leakage_diagnostic(plt, df, charts_dir, caps.dataset_name)

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run capability-aware EDA on a real transaction dataset."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=DEFAULT_RAW_DATASET_PATH,
        help="Path to the unmodified raw dataset file.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        default="paysim",
        help=f"Registered adapter name ({', '.join(list_registered_adapters())}).",
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=None,
        help="Path to an explicit confirmed JSON mapping config.",
    )
    parser.add_argument(
        "--charts-dir",
        type=Path,
        default=DEFAULT_CHARTS_DIR,
        help="Output directory for generated PNG charts.",
    )
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=DEFAULT_SUMMARY_PATH,
        help="Output path for the JSON summary statistics.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional row limit for quick sanity checks.",
    )
    args = parser.parse_args(argv)

    try:
        summary = run_eda(
            raw_path=args.raw_path,
            charts_dir=args.charts_dir,
            summary_path=args.summary_path,
            adapter_name=None if args.mapping else args.adapter,
            mapping_config_path=args.mapping,
            nrows=args.nrows,
        )
    except DatasetNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive CLI reporting
        print(f"EDA failed: {exc}", file=sys.stderr)
        return 1

    print("EDA completed successfully.")
    print(f"  Dataset:    {summary['dataset_name']} ({summary['adapter_name']})")
    print(f"  Total rows: {summary['total_rows']:,}")
    print(f"  Mode:       {summary['capabilities']['recommended_mode']}")
    print(f"  Charts dir: {args.charts_dir}")
    print(f"  Summary:    {args.summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
