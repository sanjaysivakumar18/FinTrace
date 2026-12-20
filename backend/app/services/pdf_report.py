"""Pure-Python PDF 1.4 investigation report generator (zero external dependencies)."""

from __future__ import annotations

import textwrap
import zlib
from datetime import datetime, timezone
from typing import Any


def _pdf_escape(text: str) -> str:
    """Escape characters for PDF literal strings using Latin-1 safe ASCII fallback."""
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _PdfBuilder:
    """Minimal multi-page PDF writer with crisp fintech header/section layout."""

    PAGE_W = 612  # Letter width (pt)
    PAGE_H = 792  # Letter height (pt)
    MARGIN_L = 48
    MARGIN_R = 48
    BOTTOM_Y = 54

    def __init__(self, title: str) -> None:
        self.title = title
        self.pages: list[list[str]] = []
        self.y = self.PAGE_H - 60
        self._start_page()

    def _start_page(self) -> None:
        ops: list[str] = []
        # Top dark header bar
        ops.append("0.09 0.11 0.24 rg 0 740 612 52 re f")
        ops.append("1 1 1 rg BT /F2 14 Tf 48 762 Td (FinTrace Investigation Report) Tj ET")
        ops.append(
            f"0.75 0.80 0.94 rg BT /F1 9 Tf 48 748 Td ({_pdf_escape(self.title)}) Tj ET"
        )
        self.pages.append(ops)
        self.y = 716

    def _ensure_space(self, needed: float) -> None:
        if self.y - needed < self.BOTTOM_Y:
            self._start_page()

    def section(self, heading: str) -> None:
        self._ensure_space(32)
        self.y -= 8
        ops = self.pages[-1]
        ops.append(f"0.49 0.23 0.93 rg BT /F2 11 Tf {self.MARGIN_L} {self.y:.1f} Td ({_pdf_escape(heading)}) Tj ET")
        self.y -= 5
        ops.append(f"0.82 0.85 0.92 RG 0.7 w {self.MARGIN_L} {self.y:.1f} m {self.PAGE_W - self.MARGIN_R} {self.y:.1f} l S")
        self.y -= 14

    def kv(self, key: str, value: str) -> None:
        wrapped = textwrap.wrap(value or "—", width=72) or ["—"]
        self._ensure_space(14 * len(wrapped) + 4)
        ops = self.pages[-1]
        ops.append(f"0.35 0.40 0.52 rg BT /F2 9.5 Tf {self.MARGIN_L} {self.y:.1f} Td ({_pdf_escape(key + ':')}) Tj ET")
        for idx, line in enumerate(wrapped):
            x = self.MARGIN_L + 135
            ops.append(f"0.10 0.13 0.22 rg BT /F1 9.5 Tf {x} {self.y:.1f} Td ({_pdf_escape(line)}) Tj ET")
            if idx < len(wrapped) - 1:
                self.y -= 13
        self.y -= 14

    def paragraph(self, text: str, *, indent: int = 0) -> None:
        lines = textwrap.wrap(text or "", width=max(30, 92 - indent // 5)) or [""]
        for line in lines:
            self._ensure_space(14)
            self.pages[-1].append(
                f"0.12 0.15 0.25 rg BT /F1 9.5 Tf {self.MARGIN_L + indent} {self.y:.1f} Td ({_pdf_escape(line)}) Tj ET"
            )
            self.y -= 13
        self.y -= 3

    def bullet(self, text: str) -> None:
        lines = textwrap.wrap(text or "", width=86) or [""]
        for idx, line in enumerate(lines):
            self._ensure_space(14)
            prefix = "- " if idx == 0 else "  "
            self.pages[-1].append(
                f"0.12 0.15 0.25 rg BT /F1 9.2 Tf {self.MARGIN_L + 8} {self.y:.1f} Td ({_pdf_escape(prefix + line)}) Tj ET"
            )
            self.y -= 13

    def build_bytes(self) -> bytes:
        total = len(self.pages)
        generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        for idx, ops in enumerate(self.pages, start=1):
            ops.append(
                f"0.45 0.50 0.62 rg BT /F1 8 Tf {self.MARGIN_L} 28 Td ({_pdf_escape(f'Generated {generated} | Confidential Local Investigation Record')}) Tj ET"
            )
            ops.append(
                f"0.45 0.50 0.62 rg BT /F1 8 Tf 516 28 Td (Page {idx} of {total}) Tj ET"
            )

        # Objects: 1=Catalog, 2=Pages, 3=FontF1(Helvetica), 4=FontF2(Helvetica-Bold), then per page (Page, Content)
        objs: list[bytes] = [
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
            b"",  # placeholder for Pages
            b"3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj\n",
        ]
        page_refs: list[str] = []
        next_id = 5
        for ops in self.pages:
            page_id = next_id
            content_id = next_id + 1
            next_id += 2
            page_refs.append(f"{page_id} 0 R")
            stream = "\n".join(ops).encode("latin-1", errors="replace")
            compressed = zlib.compress(stream)
            objs.append(
                f"{page_id} 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.PAGE_W} {self.PAGE_H}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >> endobj\n".encode("ascii")
            )
            objs.append(
                f"{content_id} 0 obj << /Length {len(compressed)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
                + compressed
                + b"\nendstream\nendobj\n"
            )

        objs[1] = f"2 0 obj << /Type /Pages /Kids [{' '.join(page_refs)}] /Count {len(page_refs)} >> endobj\n".encode("ascii")

        out = bytearray(b"%PDF-1.4\n")
        offsets: list[int] = [0]
        for obj in objs:
            offsets.append(len(out))
            out.extend(obj)
        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
        )
        return bytes(out)


def build_investigation_pdf(
    *,
    dataset_meta: dict[str, Any],
    dashboard_summary: dict[str, Any] | None,
    investigations: list[dict[str, Any]],
    account_details: list[dict[str, Any]] | None = None,
    case_data: dict[str, Any] | None = None,
) -> bytes:
    """Render a factual, backend-verified PDF report for a case or transaction investigation."""
    subtitle = (
        f"Case {case_data['case_id']} | Dataset {dataset_meta.get('original_filename')}"
        if case_data
        else f"Dataset {dataset_meta.get('original_filename')} ({dataset_meta.get('dataset_id')})"
    )
    pdf = _PdfBuilder(subtitle)

    if case_data:
        pdf.section("Case Summary")
        pdf.kv("Case Reference", str(case_data.get("case_id")))
        pdf.kv("Title", str(case_data.get("title")))
        pdf.kv("Status", str(case_data.get("status")))
        pdf.kv("Owner", str(case_data.get("owner_username")))
        pdf.kv("Created / Updated", f"{case_data.get('created_at_utc')} -> {case_data.get('updated_at_utc')}")
        pdf.kv("Linked Transactions", ", ".join(case_data.get("transaction_refs") or []) or "None")
        pdf.kv("Linked Accounts", ", ".join(case_data.get("account_ids") or []) or "None")
        pdf.kv("Evidence Refs", ", ".join(case_data.get("evidence_refs") or []) or "None")

    pdf.section("Dataset Information")
    pdf.kv("Dataset ID", str(dataset_meta.get("dataset_id")))
    pdf.kv("Filename", str(dataset_meta.get("original_filename")))
    if dashboard_summary:
        pdf.kv("Analysis Mode", str(dashboard_summary.get("analysis_mode") or "unavailable"))
        pdf.kv("Rows Analyzed", f"{dashboard_summary.get('slice_row_count')} total / {dashboard_summary.get('total_investigated_rows')} scored")
        ml_name = dashboard_summary.get("ml_model_name")
        ml_mode = dashboard_summary.get("ml_mode", "unavailable")
        pdf.kv("ML Model", f"{ml_name} ({ml_mode})" if ml_name else "ML ANALYSIS UNAVAILABLE (No compatible trained model)")

    for inv in investigations:
        tx_ref = str(inv.get("transaction_ref") or "Unknown")
        pdf.section(f"Transaction Evidence: {tx_ref}")
        pdf.kv("Origin -> Destination", f"{inv.get('origin_account_id') or '—'} -> {inv.get('destination_account_id') or '—'}")

        rs = inv.get("risk_score") or {}
        if rs.get("available"):
            pdf.kv(
                "Composite Triage Score",
                f"{rs.get('combined_risk_score')}/100 ({rs.get('risk_band')} band; NOT a fraud probability)",
            )
            pdf.kv("Score Components", f"ML={rs.get('ml_component_score')} | Graph={rs.get('graph_component_score')} | Weights={rs.get('weights_used')}")
        else:
            pdf.kv("Composite Triage Score", "Unavailable")

        ml = inv.get("ml_prediction")
        if ml:
            mode = ml.get("mode", "supervised")
            if mode == "unsupervised":
                pdf.kv("Anomaly Detection", f"flag={ml.get('predicted_flag')} | anomaly_score={ml.get('raw_score')} | model={ml.get('model_name')} (Not a probability)")
            else:
                prob_str = (
                    f"{ml['fraud_probability'] * 100:.2f}%"
                    if ml.get("is_calibrated") and ml.get("fraud_probability") is not None
                    else "N/A (Uncalibrated)"
                )
                pdf.kv("ML Prediction", f"flag={ml.get('predicted_flag')} | raw_score={ml.get('raw_score')} | prob={prob_str} | model={ml.get('model_name')}")
        else:
            pdf.kv("ML Prediction", "ML ANALYSIS UNAVAILABLE (No compatible trained model)")

        expl = inv.get("ml_explanation") or {}
        if expl.get("available") and expl.get("top_contributions"):
            pdf.paragraph(f"Top SHAP Feature Drivers ({expl.get('method')}):")
            for c in expl["top_contributions"][:5]:
                pdf.bullet(f"{c.get('feature_name')} = {c.get('feature_value')} ({c.get('direction')}, {float(c.get('contribution', 0)):+.4f})")
        else:
            pdf.kv("SHAP Explanation", str(expl.get("reason") or "Unavailable"))

        gv = inv.get("graph_evidence") or {}
        if gv.get("available"):
            inds = gv.get("indicators") or []
            pdf.kv("Graph Heuristic Score", f"{gv.get('graph_heuristic_score')} ({len(inds)} indicator(s))")
            for ind in inds[:6]:
                pdf.bullet(f"{ind.get('indicator_name')} [{ind.get('account_id')}]: {ind.get('explanation')}")
        else:
            pdf.kv("Graph Evidence", str(gv.get("reason") or "Unavailable"))

        if inv.get("human_readable_explanation"):
            pdf.paragraph(str(inv["human_readable_explanation"]))

    if account_details:
        pdf.section("Account Information")
        for acct in account_details:
            af = acct.get("account_features") or {}
            pdf.bullet(
                f"{acct.get('account_id')}: in_tx={af.get('in_degree', '—')}, out_tx={af.get('out_degree', '—')}, "
                f"total_volume={af.get('total_volume', '—')}, indicators={len(acct.get('indicators') or [])}"
            )

    if case_data:
        notes = case_data.get("notes") or []
        if notes:
            pdf.section("Investigator Notes")
            for n in notes:
                pdf.bullet(f"[{n.get('created_at_utc')}] {n.get('author')}: {n.get('text')}")
        history = case_data.get("history") or []
        if history:
            pdf.section("Case Audit History")
            for h in history:
                pdf.bullet(f"[{h.get('timestamp_utc')}] {h.get('actor')} ({h.get('action')}): {h.get('detail')}")

    return pdf.build_bytes()

