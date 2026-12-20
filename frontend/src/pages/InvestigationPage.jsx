import { useEffect, useState } from "react";
import {
  addCaseNote,
  createCase,
  downloadCasePdf,
  downloadInvestigationPdf,
  fetchInvestigations,
  fetchSingleInvestigation,
  listCases,
  updateCase,
} from "../services/api.js";
import { ShapDivergingChart } from "../components/Charts.jsx";
import {
  MlStatusBadge,
  RiskBadge,
  formatMlProbability,
  formatScore,
} from "../components/RiskBadge.jsx";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews.jsx";

const CASE_STATUSES = [
  "Open",
  "Under Review",
  "Confirmed Fraud",
  "False Positive",
  "Closed",
];

function caseStatusBadgeClass(status) {
  if (status === "Confirmed Fraud") return "high";
  if (status === "Under Review") return "elevated";
  if (status === "False Positive") return "low";
  if (status === "Closed") return "neutral";
  return "info";
}

export function InvestigationPage({
  datasetId,
  refreshKey = 0,
  selectedTxRef,
  onSelectTransaction,
  onOpenAccount,
  onNavigate,
}) {
  const [txList, setTxList] = useState([]);
  const [state, setState] = useState({ loading: false, error: null, record: null });
  const [cases, setCases] = useState([]);
  const [activeCaseId, setActiveCaseId] = useState("");
  const [newCaseTitle, setNewCaseTitle] = useState("");
  const [noteInput, setNoteInput] = useState("");
  const [caseError, setCaseError] = useState(null);
  const [caseBusy, setCaseBusy] = useState(false);

  async function refreshCases() {
    if (!datasetId) {
      setCases([]);
      setActiveCaseId("");
      return;
    }
    try {
      const list = await listCases(datasetId);
      setCases(list);
      setActiveCaseId((curr) =>
        curr && list.some((c) => c.case_id === curr) ? curr : list[0]?.case_id || ""
      );
    } catch {
      setCases([]);
    }
  }

  useEffect(() => {
    refreshCases();
  }, [datasetId, refreshKey]);

  useEffect(() => {
    if (!datasetId) {
      setTxList([]);
      return;
    }
    fetchInvestigations(datasetId, { limit: 100, offset: 0 })
      .then((res) => {
        const items = res.items || [];
        setTxList(items);
        if (!selectedTxRef && items.length > 0) {
          onSelectTransaction(items[0].transaction_ref);
        }
      })
      .catch(() => setTxList([]));
  }, [datasetId, refreshKey]);

  useEffect(() => {
    if (!datasetId || !selectedTxRef) {
      setState({ loading: false, error: null, record: null });
      return;
    }
    setState({ loading: true, error: null, record: null });
    fetchSingleInvestigation(datasetId, selectedTxRef)
      .then((record) => setState({ loading: false, error: null, record }))
      .catch((err) => setState({ loading: false, error: err.message, record: null }));
  }, [datasetId, selectedTxRef, refreshKey]);

  if (!datasetId) {
    return (
      <EmptyState
        title="No Dataset Selected"
        message="Select an analyzed dataset to inspect transactions."
        actionLabel="Open Datasets"
        onAction={() => onNavigate("datasets")}
      />
    );
  }

  return (
    <>
      <div className="card">
        <div className="form-row" style={{ justifyContent: "space-between" }}>
          <div className="field" style={{ flex: 1, minWidth: 240 }}>
            <label>Transaction</label>
            <select
              className="select mono"
              value={selectedTxRef || ""}
              onChange={(e) => onSelectTransaction(e.target.value)}
            >
              {txList.length === 0 && <option value="">None available</option>}
              {txList.map((item) => (
                <option key={item.transaction_ref} value={item.transaction_ref}>
                  {item.transaction_ref} · {formatScore(item.risk_score?.combined_risk_score, 2)} ({item.risk_score?.risk_band})
                </option>
              ))}
            </select>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {selectedTxRef && (
              <button
                type="button"
                className="btn"
                onClick={() => downloadInvestigationPdf(datasetId, selectedTxRef).catch((e) => setCaseError(e.message))}
              >
                Export PDF
              </button>
            )}
            <button type="button" className="btn btn-primary" onClick={() => onNavigate("assistant")}>
              Ask Assistant
            </button>
            <button type="button" className="btn" onClick={() => onNavigate("alerts")}>
              Alerts
            </button>
          </div>
        </div>
      </div>

      {state.loading && <LoadingState message="Loading transaction investigation..." />}
      {!state.loading && state.error && (
        <ErrorState title="Unable to Load Investigation" message={state.error} />
      )}
      {!state.loading && !state.error && !state.record && (
        <EmptyState
          title="Select a Transaction"
          message="Choose an investigated transaction above or click Investigate from Fraud Alerts."
        />
      )}

      {!state.loading && state.record && (() => {
        const r = state.record;
        const ml = r.ml_prediction;
        const ex = r.ml_explanation;
        const gv = r.graph_evidence;
        const rs = r.risk_score;

        return (
          <>
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">
                  Transaction <span className="mono">{r.transaction_ref}</span>
                </h3>
                <RiskBadge band={rs.risk_band} />
              </div>
              <p style={{ margin: "0 0 14px", color: "var(--text-primary)", fontSize: 13.5 }}>
                {r.human_readable_explanation}
              </p>
              <div className="kv-grid">
                <div className="kv-item">
                  <div className="kv-label">Origin</div>
                  <div className="kv-val mono">
                    {r.origin_account_id ? (
                      <button type="button" className="btn-link mono" onClick={() => onOpenAccount(r.origin_account_id)}>
                        {r.origin_account_id}
                      </button>
                    ) : "—"}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Destination</div>
                  <div className="kv-val mono">
                    {r.destination_account_id ? (
                      <button type="button" className="btn-link mono" onClick={() => onOpenAccount(r.destination_account_id)}>
                        {r.destination_account_id}
                      </button>
                    ) : "—"}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Risk Score</div>
                  <div className="kv-val mono">
                    {rs.available ? `${formatScore(rs.combined_risk_score, 2)} / 100` : "—"}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">{ml?.mode === "unsupervised" ? "Anomaly Decision" : "ML Decision"}</div>
                  <div className="kv-val"><MlStatusBadge ml={ml} /></div>
                </div>
              </div>
            </div>

            <div className="two-col">
              <div className="card">
                <div className="card-header">
                  <h3 className="card-title">
                    {ml?.mode === "unsupervised" ? "Anomaly Detection (Unsupervised)" : "ML Prediction"}
                  </h3>
                  {ml && <span className="badge info">{ml.model_name}</span>}
                </div>
                {ml ? (
                  <div className="kv-grid">
                    <div className="kv-item">
                      <div className="kv-label">{ml.mode === "unsupervised" ? "Anomaly Score" : "Raw Score"}</div>
                      <div className="kv-val mono">{formatScore(ml.raw_score, 4)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">Probability</div>
                      <div className="kv-val mono">{formatMlProbability(ml)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">Threshold</div>
                      <div className="kv-val mono">{formatScore(ml.decision_threshold, 4)}</div>
                    </div>
                    <div className="kv-item">
                      <div className="kv-label">Mode</div>
                      <div className="kv-val mono">{ml.mode}</div>
                    </div>
                  </div>
                ) : (
                  <div className="stack">
                    <div className="banner warn">
                      <strong>ML ANALYSIS UNAVAILABLE</strong> — No compatible trained model is available for this dataset.
                    </div>
                    <div className="kv-grid">
                      <div className="kv-item">
                        <div className="kv-label">ML Probability</div>
                        <div className="kv-val mono">N/A</div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-label">Model</div>
                        <div className="kv-val mono">None</div>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="card">
                <div className="card-header">
                  <h3 className="card-title">Risk Breakdown</h3>
                  <span className="badge neutral">
                    {Array.isArray(rs.available_sources) && rs.available_sources.includes("ml") && rs.available_sources.includes("graph")
                      ? "ML + Graph Heuristic"
                      : Array.isArray(rs.available_sources) && rs.available_sources.includes("graph")
                        ? "Graph-Only Heuristic"
                        : Array.isArray(rs.available_sources) && rs.available_sources.includes("ml")
                          ? "ML-Only Heuristic"
                          : "Heuristic"}
                  </span>
                </div>
                {rs.available ? (
                  <div className="stack">
                    <div className="kv-grid">
                      <div className="kv-item">
                        <div className="kv-label">ML Component</div>
                        <div className="kv-val mono">
                          {rs.ml_component_score !== null ? `${formatScore(rs.ml_component_score, 2)} (w=${rs.weights_used?.ml ?? 0})` : "—"}
                        </div>
                      </div>
                      <div className="kv-item">
                        <div className="kv-label">Graph Component</div>
                        <div className="kv-val mono">
                          {rs.graph_component_score !== null ? `${formatScore(rs.graph_component_score, 2)} (w=${rs.weights_used?.graph ?? 0})` : "—"}
                        </div>
                      </div>
                    </div>
                    <div className="bar-track" style={{ height: 12 }}>
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.min(100, rs.combined_risk_score || 0)}%`,
                          background:
                            rs.risk_band === "high"
                              ? "#ef4444"
                              : rs.risk_band === "elevated"
                                ? "#f97316"
                                : rs.risk_band === "moderate"
                                  ? "#f59e0b"
                                  : "#10b981",
                        }}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="banner warn">Risk score unavailable.</div>
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">SHAP Drivers</h3>
                {ex.available && ex.base_value !== null && (
                  <span className="card-sub mono" style={{ margin: 0 }}>Base: {ex.base_value}</span>
                )}
              </div>
              {ex.available ? (
                <ShapDivergingChart contributions={ex.top_contributions} />
              ) : (
                <div className="banner warn">{ex.reason || "Explanation unavailable."}</div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Graph Evidence</h3>
                {gv.available && (
                  <span className="badge info">Score: {formatScore(gv.graph_heuristic_score, 2)}</span>
                )}
              </div>
              {!gv.available ? (
                <div className="banner warn">Graph evidence unavailable.</div>
              ) : gv.indicators.length === 0 ? (
                <p className="card-sub">No matching graph indicators.</p>
              ) : (
                <div className="stack">
                  {gv.indicators.map((ind, idx) => (
                    <div key={`${ind.indicator_name}-${ind.account_id}-${idx}`} className="evidence-item">
                      <div className="evidence-head">
                        <span className="mono" style={{ fontWeight: 600 }}>{ind.indicator_name}</span>
                        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                          <span className="badge info">{formatScore(ind.indicator_score, 2)}</span>
                          <button type="button" className="btn btn-sm" onClick={() => onOpenAccount(ind.account_id)}>
                            {ind.account_id}
                          </button>
                        </div>
                      </div>
                      <div style={{ fontSize: 12.5, color: "var(--text-secondary)" }}>{ind.explanation}</div>
                      {ind.transaction_refs?.length > 0 && (
                        <div className="chips">
                          {ind.transaction_refs.map((ref) => (
                            <span key={ref} className="code-inline">{ref}</span>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        );
      })()}

      {(() => {
        const selectedCase = cases.find((c) => c.case_id === activeCaseId) || null;
        const r = state.record;
        const defaultTitle = r
          ? `Investigation: ${r.transaction_ref}${r.origin_account_id ? ` (${r.origin_account_id})` : ""}`
          : "New Fraud Investigation Case";

        async function handleCreateCase(e) {
          e.preventDefault();
          if (!datasetId || caseBusy) return;
          setCaseBusy(true);
          setCaseError(null);
          try {
            const accts = [r?.origin_account_id, r?.destination_account_id].filter(Boolean);
            const evRefs = (r?.graph_evidence?.indicators || []).map((i) => `${i.indicator_name}:${i.account_id}`);
            const created = await createCase(datasetId, {
              title: newCaseTitle.trim() || defaultTitle,
              transaction_refs: r?.transaction_ref ? [r.transaction_ref] : [],
              account_ids: accts,
              evidence_refs: evRefs,
              initial_note: noteInput.trim() || undefined,
            });
            setNewCaseTitle("");
            setNoteInput("");
            await refreshCases();
            setActiveCaseId(created.case_id);
          } catch (err) {
            setCaseError(err.message);
          } finally {
            setCaseBusy(false);
          }
        }

        async function handleStatusChange(nextStatus) {
          if (!selectedCase || caseBusy) return;
          setCaseBusy(true);
          setCaseError(null);
          try {
            await updateCase(datasetId, selectedCase.case_id, { status: nextStatus });
            await refreshCases();
          } catch (err) {
            setCaseError(err.message);
          } finally {
            setCaseBusy(false);
          }
        }

        async function handleAddNote(e) {
          e.preventDefault();
          if (!selectedCase || !noteInput.trim() || caseBusy) return;
          setCaseBusy(true);
          setCaseError(null);
          try {
            await addCaseNote(datasetId, selectedCase.case_id, noteInput.trim());
            setNoteInput("");
            await refreshCases();
          } catch (err) {
            setCaseError(err.message);
          } finally {
            setCaseBusy(false);
          }
        }

        return (
          <div className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Case Management ({cases.length})</h3>
                <p className="card-sub">Track review status, notes, linked evidence, and export PDF reports</p>
              </div>
              {selectedCase && (
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() => downloadCasePdf(datasetId, selectedCase.case_id).catch((e) => setCaseError(e.message))}
                >
                  Export Case PDF
                </button>
              )}
            </div>

            {caseError && <div className="banner error" style={{ marginBottom: 12 }}>{caseError}</div>}

            <form onSubmit={handleCreateCase} className="form-row" style={{ marginBottom: 14 }}>
              <div className="field" style={{ flex: 1, minWidth: 220 }}>
                <label>New Case Title</label>
                <input
                  className="input"
                  placeholder={defaultTitle}
                  value={newCaseTitle}
                  onChange={(e) => setNewCaseTitle(e.target.value)}
                />
              </div>
              <button type="submit" className="btn btn-primary" disabled={caseBusy}>
                {r ? "Open Case for Transaction" : "Create Case"}
              </button>
            </form>

            {cases.length > 0 && (
              <div className="two-col">
                <div className="stack">
                  {cases.map((c) => (
                    <div
                      key={c.case_id}
                      className="evidence-item"
                      style={{
                        cursor: "pointer",
                        borderColor: c.case_id === activeCaseId ? "var(--accent)" : undefined,
                        background: c.case_id === activeCaseId ? "var(--accent-dim)" : undefined,
                      }}
                      onClick={() => setActiveCaseId(c.case_id)}
                    >
                      <div className="evidence-head">
                        <span className="mono" style={{ fontWeight: 600 }}>{c.case_id}</span>
                        <span className={`badge ${caseStatusBadgeClass(c.status)}`}>{c.status}</span>
                      </div>
                      <div style={{ fontSize: 13 }}>{c.title}</div>
                      <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        Txs: {c.transaction_refs?.length || 0} · Accounts: {c.account_ids?.length || 0} · Notes: {c.notes?.length || 0}
                      </div>
                    </div>
                  ))}
                </div>

                {selectedCase && (
                  <div className="stack">
                    <div className="form-row" style={{ justifyContent: "space-between" }}>
                      <div className="field" style={{ flex: 1 }}>
                        <label>Case Status</label>
                        <select
                          className="select"
                          value={selectedCase.status}
                          disabled={caseBusy}
                          onChange={(e) => handleStatusChange(e.target.value)}
                        >
                          {CASE_STATUSES.map((st) => (
                            <option key={st} value={st}>{st}</option>
                          ))}
                        </select>
                      </div>
                      {r?.transaction_ref && !(selectedCase.transaction_refs || []).includes(r.transaction_ref) && (
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={caseBusy}
                          onClick={() =>
                            updateCase(datasetId, selectedCase.case_id, {
                              add_transaction_refs: [r.transaction_ref],
                              add_account_ids: [r.origin_account_id, r.destination_account_id].filter(Boolean),
                            }).then(refreshCases)
                          }
                        >
                          Link {r.transaction_ref}
                        </button>
                      )}
                    </div>

                    <div className="chips">
                      {(selectedCase.transaction_refs || []).map((tx) => (
                        <button key={tx} type="button" className="chip" onClick={() => onSelectTransaction(tx)}>
                          {tx}
                        </button>
                      ))}
                      {(selectedCase.account_ids || []).map((aid) => (
                        <button key={aid} type="button" className="chip" onClick={() => onOpenAccount(aid)}>
                          {aid}
                        </button>
                      ))}
                    </div>

                    <form onSubmit={handleAddNote} style={{ display: "flex", gap: 8 }}>
                      <input
                        className="input"
                        style={{ flex: 1 }}
                        placeholder="Add investigator note..."
                        value={noteInput}
                        onChange={(e) => setNoteInput(e.target.value)}
                      />
                      <button type="submit" className="btn btn-sm" disabled={caseBusy || !noteInput.trim()}>
                        Add Note
                      </button>
                    </form>

                    {(selectedCase.notes || []).length > 0 && (
                      <div className="stack" style={{ gap: 6, maxHeight: 160, overflowY: "auto" }}>
                        {selectedCase.notes.map((n) => (
                          <div key={n.note_id} className="evidence-item" style={{ padding: "8px 10px" }}>
                            <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                              {n.author} · {n.created_at_utc}
                            </div>
                            <div style={{ fontSize: 12.5 }}>{n.text}</div>
                          </div>
                        ))}
                      </div>
                    )}

                    {(selectedCase.history || []).length > 0 && (
                      <div>
                        <div className="kv-label" style={{ marginBottom: 4 }}>Audit History</div>
                        <div className="stack" style={{ gap: 4, maxHeight: 130, overflowY: "auto" }}>
                          {selectedCase.history.slice().reverse().map((h, idx) => (
                            <div key={idx} style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                              <span className="mono">{h.actor}</span> · {h.detail}
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })()}
    </>
  );
}

