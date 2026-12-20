"""Leakage-safe chronological and fallback dataset splitting utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit


@dataclass
class SplitStats:
    """Exact row, class-balance, and time-range metadata for a dataset split."""

    name: str
    row_count: int
    fraction_of_total: float
    positive_count: int | None
    prevalence_pct: float | None
    time_min: str | None
    time_max: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetSplits:
    """Disjoint train, validation, and test row-index arrays + audit metadata."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    temporal_split: bool
    time_column: str | None
    stats: dict[str, SplitStats]
    warnings: list[str]


def _compute_split_stats(
    name: str,
    indices: np.ndarray,
    total_rows: int,
    y: np.ndarray | None,
    time_series: pd.Series | None,
) -> SplitStats:
    row_count = int(len(indices))
    pos_count: int | None = None
    prev_pct: float | None = None
    if y is not None and row_count > 0:
        pos_count = int(np.sum(y[indices] == 1))
        prev_pct = round((pos_count / row_count) * 100.0, 6)

    t_min: str | None = None
    t_max: str | None = None
    if time_series is not None and row_count > 0:
        sub = time_series.iloc[indices].dropna()
        if not sub.empty:
            t_min = str(sub.min())
            t_max = str(sub.max())

    return SplitStats(
        name=name,
        row_count=row_count,
        fraction_of_total=round((row_count / total_rows) if total_rows else 0.0, 6),
        positive_count=pos_count,
        prevalence_pct=prev_pct,
        time_min=t_min,
        time_max=t_max,
    )


def _atomic_temporal_boundaries(
    time_values: pd.Series,
    train_frac: float,
    val_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices chronologically keeping identical time values wholly in one split."""
    n = len(time_values)
    order = np.argsort(time_values.to_numpy(), kind="mergesort")
    sorted_times = time_values.to_numpy()[order]

    raw_train_cut = max(1, min(n - 2, int(round(n * train_frac))))
    raw_val_cut = max(raw_train_cut + 1, min(n - 1, int(round(n * (train_frac + val_frac)))))

    # Advance or align cut points to boundaries where sorted_times changes value.
    train_boundary_val = sorted_times[raw_train_cut - 1]
    train_cut = int(np.searchsorted(sorted_times, train_boundary_val, side="right"))

    if train_cut >= n - 1:
        train_cut = int(np.searchsorted(sorted_times, train_boundary_val, side="left"))

    val_target_idx = max(train_cut, raw_val_cut - 1)
    val_boundary_val = sorted_times[val_target_idx]
    val_cut = int(np.searchsorted(sorted_times, val_boundary_val, side="right"))

    if val_cut >= n:
        val_cut = int(np.searchsorted(sorted_times, val_boundary_val, side="left"))

    if train_cut <= 0 or val_cut <= train_cut or val_cut >= n:
        raise ValueError(
            "Unable to create three non-empty atomic chronological splits; "
            "dataset has too few distinct time values."
        )

    return order[:train_cut], order[train_cut:val_cut], order[val_cut:]


def split_dataset(
    df: pd.DataFrame,
    *,
    time_column: str | None = None,
    target_column: str | None = None,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    random_state: int = 42,
) -> DatasetSplits:
    """Create disjoint train / validation / test index splits with strict audit metadata."""
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and (train_frac + val_frac) < 1.0):
        raise ValueError("train_frac and val_frac must be positive and sum to less than 1.0.")

    n = len(df)
    if n < 3:
        raise ValueError("At least 3 rows are required to create train/val/test splits.")

    y = df[target_column].to_numpy(dtype=np.int8) if target_column and target_column in df.columns else None
    warnings: list[str] = []

    use_temporal = (
        time_column is not None
        and time_column in df.columns
        and bool(df[time_column].notna().all())
        and int(df[time_column].nunique(dropna=True)) >= 3
    )

    if use_temporal:
        assert time_column is not None
        time_series = df[time_column]
        train_idx, val_idx, test_idx = _atomic_temporal_boundaries(
            time_series, train_frac=train_frac, val_frac=val_frac
        )
        temporal_split = True
    else:
        time_series = df[time_column] if time_column and time_column in df.columns else None
        temporal_split = False
        warnings.append(
            "WARNING: Non-temporal fallback split used because a complete time column with "
            ">=3 distinct values is unavailable. Results may be optimistic for temporal data."
        )
        test_size = 1.0 - (train_frac + val_frac)
        rel_val_size = val_frac / (train_frac + val_frac)
        all_idx = np.arange(n)

        if y is not None and set(np.unique(y)) == {0, 1} and np.sum(y == 1) >= 3:
            outer = StratifiedShuffleSplit(
                n_splits=1, test_size=test_size, random_state=random_state
            )
            train_val_pos, test_pos = next(outer.split(all_idx, y))
            train_val_idx = all_idx[train_val_pos]
            test_idx = all_idx[test_pos]

            inner = StratifiedShuffleSplit(
                n_splits=1, test_size=rel_val_size, random_state=random_state
            )
            tr_pos, va_pos = next(inner.split(train_val_idx, y[train_val_idx]))
            train_idx = train_val_idx[tr_pos]
            val_idx = train_val_idx[va_pos]
        else:
            outer = ShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_val_pos, test_pos = next(outer.split(all_idx))
            train_val_idx = all_idx[train_val_pos]
            test_idx = all_idx[test_pos]

            inner = ShuffleSplit(n_splits=1, test_size=rel_val_size, random_state=random_state)
            tr_pos, va_pos = next(inner.split(train_val_idx))
            train_idx = train_val_idx[tr_pos]
            val_idx = train_val_idx[va_pos]

    stats = {
        "train": _compute_split_stats("train", train_idx, n, y, time_series),
        "validation": _compute_split_stats("validation", val_idx, n, y, time_series),
        "test": _compute_split_stats("test", test_idx, n, y, time_series),
    }

    if y is not None:
        rates = [s.prevalence_pct for s in stats.values() if s.prevalence_pct is not None]
        has_shift = bool(
            rates
            and (
                (min(rates) == 0 and max(rates) > 0)
                or (min(rates) > 0 and (max(rates) / min(rates)) >= 2.0)
            )
        )
        if has_shift:
            warnings.append(
                f"Significant class-prevalence shift across splits: "
                f"train={stats['train'].prevalence_pct:.4f}%, "
                f"val={stats['validation'].prevalence_pct:.4f}%, "
                f"test={stats['test'].prevalence_pct:.4f}%. "
                "Report prevalence alongside all metrics; thresholds and calibration "
                "may shift across time windows."
            )

    return DatasetSplits(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        temporal_split=temporal_split,
        time_column=time_column if temporal_split else None,
        stats=stats,
        warnings=warnings,
    )


def carve_calibration_split(
    train_idx: np.ndarray,
    df: pd.DataFrame,
    *,
    time_column: str | None = None,
    target_column: str | None = None,
    calibration_frac: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Carve a disjoint calibration subset strictly from the training split.

    Never touches validation or test rows. Uses chronological tail splitting when a
    valid time column is present; falls back to stratified/random split inside train.
    """
    n_train = len(train_idx)
    if n_train < 20:
        raise ValueError("Training split too small to carve a dedicated calibration subset.")

    if (
        time_column is not None
        and time_column in df.columns
        and bool(df[time_column].iloc[train_idx].notna().all())
        and int(df[time_column].iloc[train_idx].nunique()) >= 2
    ):
        t_vals = df[time_column].iloc[train_idx].to_numpy()
        order = np.argsort(t_vals, kind="mergesort")
        sorted_t = t_vals[order]
        raw_cut = max(1, min(n_train - 1, int(round(n_train * (1.0 - calibration_frac)))))
        boundary_val = sorted_t[raw_cut - 1]
        cut = int(np.searchsorted(sorted_t, boundary_val, side="right"))
        if cut >= n_train:
            cut = int(np.searchsorted(sorted_t, boundary_val, side="left"))
        if 0 < cut < n_train:
            return train_idx[order[:cut]], train_idx[order[cut:]], "train_chronological_holdout"

    if target_column and target_column in df.columns:
        y_tr = df[target_column].iloc[train_idx].to_numpy(dtype=np.int8)
        if set(np.unique(y_tr)) == {0, 1} and int(np.sum(y_tr == 1)) >= 2:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=calibration_frac, random_state=random_state
            )
            fit_pos, cal_pos = next(splitter.split(train_idx, y_tr))
            return train_idx[fit_pos], train_idx[cal_pos], "train_stratified_holdout"

    splitter = ShuffleSplit(
        n_splits=1, test_size=calibration_frac, random_state=random_state
    )
    fit_pos, cal_pos = next(splitter.split(train_idx))
    return train_idx[fit_pos], train_idx[cal_pos], "train_random_holdout"

