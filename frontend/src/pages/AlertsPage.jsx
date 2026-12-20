import { useEffect, useState } from "react";
import { fetchAlerts } from "../services/api.js";
import {
  MlStatusBadge,
  RiskBadge,
  formatMlProbability,
  formatScore,
} from "../components/RiskBadge.jsx";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews.jsx";

const PAGE_SIZE = 20;

export function AlertsPage({ datasetId, refreshKey = 0, onNavigate, onSelectTransaction, onOpenAccount }) {
  const [riskBand, setRiskBand] = useState("all");
  const [minScore, setMinScore] = useState("");
  const [offset, setOffset] = useState(0);
  const [state, setState] = useState({ loading: true, error: null, data: null });

  async function load() {
    if (!datasetId) {
      setState({ loading: false, error: null, data: null });
      return;
    }
    setState((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await fetchAlerts(datasetId, {
        risk_band: riskBand,
        min_score: minScore,
        offset,
        limit: PAGE_SIZE,
      });
      setState({ loading: false, error: null, data });
    } catch (err) {
      setState({ loading: false, error: err.message, data: null });
    }
  }

  useEffect(() => {
    load();
  }, [datasetId, riskBand, minScore, offset, refreshKey]);

  if (!datasetId) {
    return (
      <EmptyState
        title="No Dataset Selected"
        message="Select an analyzed dataset to view alerts."
        actionLabel="Open Datasets"
        onAction={() => onNavigate("datasets")}
      />
    );
  }

  return (
    <>
      <div className="card">
        <div className="form-row">
          <div className="field">
            <label>Risk Band</label>
            <select
              className="select"
              value={riskBand}
              onChange={(e) => {
                setOffset(0);
                setRiskBand(e.target.value);
              }}
            >
              <option value="all">All</option>
              <option value="high">High</option>
              <option value="elevated">Elevated</option>
              <option value="moderate">Moderate</option>
              <option value="low">Low</option>
              <option value="unavailable">Unavailable</option>
            </select>
          </div>
          <div className="field">
            <label>Min Score</label>
            <input
              className="input mono"
              type="number"
              min="0"
              max="100"
              step="1"
              placeholder="0–100"
              value={minScore}
              onChange={(e) => {
                setOffset(0);
                setMinScore(e.target.value);
              }}
              style={{ width: 110 }}
            />
          </div>
          <button type="button" className="btn" onClick={load}>
            Refresh
          </button>
        </div>
      </div>

      {state.loading && <LoadingState message="Loading alerts..." />}
      {!state.loading && state.error && (
        <ErrorState title="Alerts Unavailable" message={state.error} onRetry={load} />
      )}
      {!state.loading && !state.error && state.data && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Alerts ({state.data.total})</h3>
          </div>

          {state.data.items.length === 0 ? (
            <p className="card-sub">No matching alerts.</p>
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Tx Ref</th>
                    <th>Accounts</th>
                    <th>ML</th>
                    <th>Raw Score</th>
                    <th>Probability</th>
                    <th>Graph</th>
                    <th>Risk Score</th>
                    <th>Band</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {state.data.items.map((item) => {
                    const ml = item.ml_prediction;
                    const gv = item.graph_evidence;
                    const rs = item.risk_score;
                    return (
                      <tr
                        key={item.transaction_ref}
                        className="clickable"
                        onClick={() => onSelectTransaction(item.transaction_ref)}
                      >
                        <td className="mono">{item.transaction_ref}</td>
                        <td className="mono" style={{ fontSize: 11.5 }}>
                          {item.origin_account_id ? (
                            <button
                              type="button"
                              className="btn-link mono"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenAccount(item.origin_account_id);
                              }}
                            >
                              {item.origin_account_id}
                            </button>
                          ) : (
                            "—"
                          )}
                          {" → "}
                          {item.destination_account_id ? (
                            <button
                              type="button"
                              className="btn-link mono"
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenAccount(item.destination_account_id);
                              }}
                            >
                              {item.destination_account_id}
                            </button>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td>
                          <MlStatusBadge ml={ml} />
                        </td>
                        <td className="mono">{ml ? formatScore(ml.raw_score, 4) : "—"}</td>
                        <td className="mono">{formatMlProbability(ml)}</td>
                        <td>
                          {gv.available ? (
                            <span className="mono">
                              {gv.indicators.length} hit{gv.indicators.length === 1 ? "" : "s"}{" "}
                              <span style={{ color: "var(--text-muted)" }}>
                                ({formatScore(gv.graph_heuristic_score, 2)})
                              </span>
                              {gv.indicators.length > 0 && ["moderate", "elevated", "high"].includes(rs?.risk_band) && (
                                <span className="badge elevated" style={{ marginLeft: 6, fontSize: 10 }}>
                                  Graph Risk Flagged
                                </span>
                              )}
                            </span>
                          ) : (
                            <span className="badge unavailable">unavailable</span>
                          )}
                        </td>
                        <td className="mono" style={{ fontWeight: 600 }}>
                          {rs.available ? (
                            <>
                              {formatScore(rs.combined_risk_score, 2)}
                              {Array.isArray(rs.available_sources) && rs.available_sources.length > 0 && (
                                <span style={{ color: "var(--text-muted)", fontWeight: 400, marginLeft: 6, fontSize: 11 }}>
                                  {rs.available_sources.includes("ml") && rs.available_sources.includes("graph")
                                    ? "ML+Graph"
                                    : rs.available_sources.includes("ml")
                                    ? "ML"
                                    : "Graph"}
                                </span>
                              )}
                            </>
                          ) : "—"}
                        </td>
                        <td><RiskBadge band={rs.risk_band} /></td>
                        <td>
                          <button type="button" className="btn btn-sm">Investigate</button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          <div className="pagination">
            <span>
              Showing {state.data.items.length === 0 ? 0 : offset + 1}–{offset + state.data.items.length} of{" "}
              {state.data.total}
            </span>
            <div style={{ display: "flex", gap: 8 }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset === 0}
                onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset + PAGE_SIZE >= state.data.total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
              >
                Next
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}

