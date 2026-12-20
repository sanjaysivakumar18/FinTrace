"""Link Phase 4 graph indicators to transactions with anti-double-counting logic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Final

from app.explainability.models import GraphEvidence

# Independent evidence families to prevent correlated indicators from double-counting.
INDICATOR_FAMILIES: Final[dict[str, str]] = {
    "high_frequency_transfers": "activity_scale",
    "unusually_high_volume": "activity_scale",
    "high_counterparty_connectivity": "activity_scale",
    "concentrated_transaction_flow": "flow_concentration",
    "potential_circular_flow": "structural_pattern",
    "unusual_connected_group": "structural_pattern",
}

DEFAULT_FAMILY_WEIGHTS: Final[dict[str, float]] = {
    "activity_scale": 0.45,
    "flow_concentration": 0.55,
    "structural_pattern": 0.75,
}


def compute_deduplicated_graph_score(
    indicators: list[dict[str, Any]],
    *,
    family_weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    """Collapse correlated indicators via family max + noisy-OR into [0.0, 1.0]."""
    if not indicators:
        return 0.0, {}

    weights = family_weights or DEFAULT_FAMILY_WEIGHTS
    family_max: dict[str, float] = {}
    for ind in indicators:
        name = str(ind.get("indicator_name", "unknown"))
        family = INDICATOR_FAMILIES.get(name, "other")
        score = float(min(1.0, max(0.0, float(ind.get("indicator_score", 0.0)))))
        family_max[family] = max(family_max.get(family, 0.0), score)

    # Noisy-OR across distinct evidence families only.
    complement = 1.0
    for family, fam_score in family_max.items():
        w = float(min(1.0, max(0.0, weights.get(family, 0.35))))
        complement *= 1.0 - (w * fam_score)

    combined = round(min(1.0, max(0.0, 1.0 - complement)), 6)
    return combined, {k: round(v, 4) for k, v in sorted(family_max.items())}


class GraphEvidenceLinker:
    """Indexes graph indicators by account ID & transaction ref without dataset assumptions."""

    def __init__(
        self,
        indicators: list[dict[str, Any]] | None,
        *,
        unavailable_reason: str | None = None,
        family_weights: dict[str, float] | None = None,
    ) -> None:
        self.available = indicators is not None
        self.unavailable_reason = unavailable_reason
        self.family_weights = family_weights or DEFAULT_FAMILY_WEIGHTS
        self._by_account: dict[str, list[dict[str, Any]]] = {}
        self._by_tx_ref: dict[str, list[dict[str, Any]]] = {}

        if indicators is not None:
            for ind in indicators:
                acct = ind.get("account_id")
                if acct is not None and str(acct).strip():
                    self._by_account.setdefault(str(acct).strip(), []).append(ind)
                for ref in ind.get("transaction_refs", []) or []:
                    ref_s = str(ref).strip()
                    if ref_s:
                        self._by_tx_ref.setdefault(ref_s, []).append(ind)

    @classmethod
    def from_json(cls, path: str | Path | None) -> GraphEvidenceLinker:
        if path is None:
            return cls(None, unavailable_reason="No graph indicators file supplied.")
        file_path = Path(path).expanduser()
        if not file_path.is_file():
            return cls(
                None,
                unavailable_reason=f"Graph indicators file not found: {file_path}",
            )
        data = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Graph indicators JSON must be a list of indicator objects.")
        return cls(data)

    def link_transaction(
        self,
        *,
        origin_account_id: str | None = None,
        destination_account_id: str | None = None,
        transaction_ref: str | None = None,
    ) -> GraphEvidence:
        """Retrieve deduplicated graph indicators linked to a transaction or its accounts."""
        if not self.available:
            return GraphEvidence(
                available=False,
                origin_account_id=origin_account_id,
                destination_account_id=destination_account_id,
                reason=self.unavailable_reason or "Graph evidence unavailable.",
            )

        if not origin_account_id and not destination_account_id and not transaction_ref:
            return GraphEvidence(
                available=False,
                reason="Transaction lacks account IDs and transaction reference for graph lookup.",
            )

        matched: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        def _collect(items: list[dict[str, Any]]) -> None:
            for item in items:
                ev = item.get("evidence", {}) or {}
                sub_key = str(ev.get("group_id") or ev.get("cycle_accounts") or "")
                key = (
                    str(item.get("indicator_name", "")),
                    str(item.get("account_id", "")),
                    sub_key,
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    matched.append(item)

        if origin_account_id:
            _collect(self._by_account.get(str(origin_account_id).strip(), []))
        if destination_account_id:
            _collect(self._by_account.get(str(destination_account_id).strip(), []))
        if transaction_ref:
            _collect(self._by_tx_ref.get(str(transaction_ref).strip(), []))

        all_refs: list[str] = []
        seen_refs: set[str] = set()
        for item in matched:
            for ref in item.get("transaction_refs", []) or []:
                ref_s = str(ref)
                if ref_s and ref_s not in seen_refs:
                    seen_refs.add(ref_s)
                    all_refs.append(ref_s)

        graph_score, family_scores = compute_deduplicated_graph_score(
            matched, family_weights=self.family_weights
        )
        dedup_note = (
            "Correlated indicators are grouped into families (activity_scale, "
            "flow_concentration, structural_pattern); only the max score per family enters "
            "the noisy-OR aggregation to avoid double-counting."
        )
        return GraphEvidence(
            available=True,
            origin_account_id=origin_account_id,
            destination_account_id=destination_account_id,
            indicators=matched,
            transaction_refs=all_refs[:20],
            family_scores=family_scores,
            graph_heuristic_score=graph_score,
            deduplication_note=dedup_note,
            reason=None if matched else "No graph indicators matched this transaction or its accounts.",
        )

