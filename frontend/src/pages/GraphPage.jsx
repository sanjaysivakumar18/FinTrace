import { useEffect, useMemo, useState } from "react";
import {
  fetchAccountInvestigation,
  fetchAccountTimeline,
  fetchGraphSummary,
} from "../services/api.js";
import { formatNumber, formatScore } from "../components/RiskBadge.jsx";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews.jsx";

function layoutRadialGraph(neighborhood, width = 760, height = 420) {
  const nodes = neighborhood?.nodes || [];
  const edges = neighborhood?.edges || [];
  const cx = width / 2;
  const cy = height / 2;

  const byHop = new Map();
  for (const n of nodes) {
    const hop = n.hop_distance || 0;
    if (!byHop.has(hop)) byHop.set(hop, []);
    byHop.get(hop).push(n);
  }

  const pos = new Map();
  for (const [hop, group] of byHop.entries()) {
    if (hop === 0) {
      group.forEach((n) => pos.set(n.account_id, { x: cx, y: cy }));
    } else {
      const r = hop === 1 ? 125 : Math.min(200, 125 + (hop - 1) * 58);
      group.forEach((n, idx) => {
        const angle = (2 * Math.PI * idx) / group.length - Math.PI / 2;
        pos.set(n.account_id, {
          x: cx + r * 1.3 * Math.cos(angle),
          y: cy + r * 0.85 * Math.sin(angle),
        });
      });
    }
  }
  return { pos, nodes, edges };
}

export function GraphPage({ datasetId, refreshKey = 0, selectedAccountId, onSelectAccount, onSelectTransaction, onNavigate }) {
  const [summaryState, setSummaryState] = useState({ loading: true, error: null, data: null });
  const [searchInput, setSearchInput] = useState(selectedAccountId || "");
  const [maxHops, setMaxHops] = useState(2);
  const [maxNodes, setMaxNodes] = useState(35);
  const [accountState, setAccountState] = useState({ loading: false, error: null, data: null });
  const [timeline, setTimeline] = useState({ loading: false, data: null });
  const [timelineFilter, setTimelineFilter] = useState("all");
  const [hoveredNode, setHoveredNode] = useState(null);

  useEffect(() => {
    if (selectedAccountId) setSearchInput(selectedAccountId);
  }, [selectedAccountId]);

  useEffect(() => {
    if (!datasetId) {
      setSummaryState({ loading: false, error: null, data: null });
      return;
    }
    setSummaryState({ loading: true, error: null, data: null });
    fetchGraphSummary(datasetId)
      .then((data) => {
        setSummaryState({ loading: false, error: null, data });
        if (!selectedAccountId && data.groups?.length > 0 && data.groups[0].sample_accounts?.length > 0) {
          onSelectAccount(data.groups[0].sample_accounts[0]);
        }
      })
      .catch((err) => setSummaryState({ loading: false, error: err.message, data: null }));
  }, [datasetId, refreshKey]);

  useEffect(() => {
    if (!datasetId || !selectedAccountId || !summaryState.data?.graph_available) {
      setAccountState({ loading: false, error: null, data: null });
      return;
    }
    setAccountState({ loading: true, error: null, data: null });
    fetchAccountInvestigation(datasetId, selectedAccountId, maxHops, maxNodes)
      .then((data) => setAccountState({ loading: false, error: null, data }))
      .catch((err) => setAccountState({ loading: false, error: err.message, data: null }));
    setTimeline({ loading: true, data: null });
    fetchAccountTimeline(datasetId, selectedAccountId, 100)
      .then((data) => setTimeline({ loading: false, data }))
      .catch(() => setTimeline({ loading: false, data: null }));
  }, [datasetId, selectedAccountId, maxHops, maxNodes, summaryState.data?.graph_available, refreshKey]);

  const layout = useMemo(
    () => layoutRadialGraph(accountState.data?.neighborhood),
    [accountState.data?.neighborhood]
  );

  if (!datasetId) {
    return (
      <EmptyState
        title="No Dataset Selected"
        message="Select an analyzed dataset in Dataset Management to explore account relationships."
        actionLabel="Go to Dataset Management"
        onAction={() => onNavigate("datasets")}
      />
    );
  }

  if (summaryState.loading) return <LoadingState message="Loading graph summary..." />;
  if (summaryState.error) {
    return <ErrorState title="Unable to Load Graph" message={summaryState.error} />;
  }

  const gsum = summaryState.data;
  if (!gsum.graph_available) {
    return (
      <EmptyState
        title="Graph Analysis Unavailable"
        message={gsum.reason || "This dataset does not contain sufficient origin and destination account identifiers."}
        actionLabel="Back to Dashboard"
        onAction={() => onNavigate("dashboard")}
      />
    );
  }

  const stats = gsum.summary;
  const quickAccounts = (gsum.groups || [])
    .slice(0, 6)
    .flatMap((g) => (g.sample_accounts || []).slice(0, 2));

  function handleSearch(e) {
    e.preventDefault();
    const trimmed = searchInput.trim();
    if (trimmed) onSelectAccount(trimmed);
  }

  return (
    <>
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Accounts</div>
          <div className="kpi-value">{formatNumber(stats?.unique_accounts_full)}</div>
          <div className="kpi-meta">{formatNumber(stats?.unique_directed_edges_full)} edges</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Graph Nodes</div>
          <div className="kpi-value">{formatNumber(stats?.bounded_graph_nodes)}</div>
          <div className="kpi-meta">{formatNumber(stats?.bounded_graph_edges)} edges loaded</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Indicators</div>
          <div className="kpi-value">{formatNumber(stats?.indicator_total)}</div>
          <div className="kpi-meta">Heuristic signals</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">Groups</div>
          <div className="kpi-value">{formatNumber(gsum.groups?.length || 0)}</div>
          <div className="kpi-meta">Connected components</div>
        </div>
      </div>

      <div className="card">
        <form onSubmit={handleSearch} className="form-row">
          <div className="field" style={{ flex: 1, minWidth: 220 }}>
            <label>Account ID</label>
            <input
              className="input mono"
              placeholder="Enter account ID (e.g. C467632528)"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
            />
          </div>
          <div className="field">
            <label>Hops</label>
            <select className="select" value={maxHops} onChange={(e) => setMaxHops(Number(e.target.value))}>
              <option value={1}>1 hop</option>
              <option value={2}>2 hops</option>
              <option value={3}>3 hops</option>
              <option value={4}>4 hops</option>
            </select>
          </div>
          <div className="field">
            <label>Max Nodes</label>
            <select className="select" value={maxNodes} onChange={(e) => setMaxNodes(Number(e.target.value))}>
              <option value={20}>20 nodes</option>
              <option value={35}>35 nodes</option>
              <option value={60}>60 nodes</option>
              <option value={100}>100 nodes</option>
            </select>
          </div>
          <button type="submit" className="btn btn-primary">Inspect</button>
        </form>
        {quickAccounts.length > 0 && (
          <div style={{ marginTop: 12 }}>
            <span className="card-sub" style={{ marginRight: 8 }}>Quick pick:</span>
            <span className="chips" style={{ display: "inline-flex", verticalAlign: "middle" }}>
              {Array.from(new Set(quickAccounts)).slice(0, 8).map((id) => (
                <button
                  type="button"
                  key={id}
                  className="chip"
                  onClick={() => onSelectAccount(id)}
                >
                  {id}
                </button>
              ))}
            </span>
          </div>
        )}
      </div>

      <div className="three-two">
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Account Network</h3>
            {accountState.data?.neighborhood?.truncated && (
              <span className="badge moderate">Limit: {maxNodes} nodes</span>
            )}
          </div>

          {accountState.loading && <LoadingState message="Loading network..." />}
          {!accountState.loading && accountState.error && (
            <ErrorState title="Account Not Found" message={accountState.error} />
          )}
          {!accountState.loading && !accountState.error && layout.nodes.length === 0 && (
            <div className="banner warn">No edges found for this account.</div>
          )}
          {!accountState.loading && !accountState.error && layout.nodes.length > 0 && (
            <>
              <div className="graph-canvas-wrap">
                <svg viewBox="0 0 760 420" style={{ width: "100%", height: 420, display: "block" }}>
                  <defs>
                    <marker
                      id="arrow"
                      viewBox="0 0 10 10"
                      refX="20"
                      refY="5"
                      markerWidth="6"
                      markerHeight="6"
                      orient="auto-start-reverse"
                    >
                      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
                    </marker>
                  </defs>

                  {layout.edges.map((e, idx) => {
                    const a = layout.pos.get(e.origin_account_id);
                    const b = layout.pos.get(e.destination_account_id);
                    if (!a || !b) return null;
                    const strokeW = Math.min(4, 1 + Math.log10((e.tx_count || 1) + 1) * 1.5);
                    return (
                      <line
                        key={`${e.origin_account_id}-${e.destination_account_id}-${idx}`}
                        x1={a.x}
                        y1={a.y}
                        x2={b.x}
                        y2={b.y}
                        stroke={e.tx_count > 1 ? "#f59e0b" : "#475569"}
                        strokeWidth={strokeW}
                        strokeOpacity="0.8"
                        markerEnd="url(#arrow)"
                      >
                        <title>
                          {e.origin_account_id} → {e.destination_account_id} | {e.tx_count} tx | total {formatScore(e.abs_total_amount, 2)}
                        </title>
                      </line>
                    );
                  })}

                  {layout.nodes.map((n) => {
                    const p = layout.pos.get(n.account_id);
                    if (!p) return null;
                    const isSeed = n.hop_distance === 0;
                    const isHover = hoveredNode?.account_id === n.account_id;
                    const r = isSeed ? 15 : Math.min(12, 7 + Math.log2(n.in_edge_count + n.out_edge_count + 1));
                    const fill = isSeed ? "#38bdf8" : n.hop_distance === 1 ? "#1e3a5f" : "#16223a";
                    const stroke = isSeed ? "#e0f2fe" : isHover ? "#38bdf8" : "#64748b";
                    return (
                      <g
                        key={n.account_id}
                        style={{ cursor: "pointer" }}
                        onClick={() => onSelectAccount(n.account_id)}
                        onMouseEnter={() => setHoveredNode(n)}
                        onMouseLeave={() => setHoveredNode(null)}
                      >
                        <circle cx={p.x} cy={p.y} r={r} fill={fill} stroke={stroke} strokeWidth={isSeed ? 2.5 : 1.5} />
                        <text
                          x={p.x}
                          y={p.y + r + 12}
                          textAnchor="middle"
                          fontSize="10"
                          fill={isSeed ? "#e2e8f0" : "#94a3b8"}
                          fontFamily="ui-monospace, monospace"
                        >
                          {n.account_id.length > 12 ? `${n.account_id.slice(0, 10)}…` : n.account_id}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>
              <div className="graph-legend">
                <span><span className="legend-dot" style={{ background: "#38bdf8" }} />Selected</span>
                <span><span className="legend-dot" style={{ background: "#1e3a5f", border: "1px solid #64748b" }} />Counterparty</span>
                <span><span className="legend-dot" style={{ background: "#f59e0b" }} />Repeated</span>
                {hoveredNode && (
                  <span className="mono" style={{ marginLeft: "auto", color: "var(--text-primary)" }}>
                    {hoveredNode.account_id} · in={hoveredNode.in_edge_count} out={hoveredNode.out_edge_count}
                  </span>
                )}
              </div>
            </>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Account Profile</h3>
            <span className="mono card-sub" style={{ margin: 0 }}>{selectedAccountId || "—"}</span>
          </div>

          {accountState.data?.account_features ? (
            <div className="stack">
              <div className="kv-grid">
                <div className="kv-item">
                  <div className="kv-label">In / Out</div>
                  <div className="kv-val mono">
                    {accountState.data.account_features.in_degree} / {accountState.data.account_features.out_degree}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Counterparties</div>
                  <div className="kv-val mono">
                    {accountState.data.account_features.total_unique_counterparties}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Incoming</div>
                  <div className="kv-val mono">
                    {formatNumber(accountState.data.account_features.incoming_total_amount, 2)}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Outgoing</div>
                  <div className="kv-val mono">
                    {formatNumber(accountState.data.account_features.outgoing_total_amount, 2)}
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Top Share</div>
                  <div className="kv-val mono">
                    {(accountState.data.account_features.top_counterparty_share * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="kv-item">
                  <div className="kv-label">Frequency</div>
                  <div className="kv-val mono">
                    {formatScore(accountState.data.account_features.tx_frequency, 3)}
                  </div>
                </div>
              </div>

              <h4 style={{ margin: "6px 0 0", fontSize: 12.5 }}>
                Indicators ({accountState.data.indicators?.length || 0})
              </h4>
              {(accountState.data.indicators || []).length === 0 ? (
                <p className="card-sub">No linked indicators.</p>
              ) : (
                accountState.data.indicators.map((ind, idx) => (
                  <div key={idx} className="evidence-item">
                    <div className="evidence-head">
                      <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>{ind.indicator_name}</span>
                      <span className="badge info">{formatScore(ind.indicator_score, 2)}</span>
                    </div>
                    <div style={{ fontSize: 12, color: "var(--text-secondary)" }}>{ind.explanation}</div>
                  </div>
                ))
              )}
            </div>
          ) : (
            <p className="card-sub">Select an account to view its profile.</p>
          )}
        </div>
      </div>

      {selectedAccountId && timeline.data?.available && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                Account Activity Timeline <span className="mono">{selectedAccountId}</span>
              </h3>
              <p className="card-sub">
                {formatNumber(timeline.data.total_events || 0)} chronological transactions
              </p>
            </div>
            <div style={{ display: "flex", gap: 6 }}>
              {["all", "incoming", "outgoing"].map((dir) => (
                <button
                  key={dir}
                  type="button"
                  className={`network-tab${timelineFilter === dir ? " active" : ""}`}
                  onClick={() => setTimelineFilter(dir)}
                >
                  {dir === "all" ? "All" : dir === "incoming" ? "Incoming" : "Outgoing"}
                </button>
              ))}
            </div>
          </div>

          {(() => {
            const events = (timeline.data.events || []).filter(
              (ev) => timelineFilter === "all" || ev.direction === timelineFilter
            );
            if (events.length === 0) {
              return <p className="card-sub">No matching transactions.</p>;
            }
            return (
              <div className="table-wrap" style={{ maxHeight: 300, overflowY: "auto" }}>
                <table>
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Tx Ref</th>
                      <th>Direction</th>
                      <th>Counterparty</th>
                      <th>Type</th>
                      <th>Amount</th>
                      <th>Indicators</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.map((ev) => (
                      <tr key={`${ev.transaction_ref}-${ev.direction}`}>
                        <td className="mono" style={{ fontSize: 11.5 }}>{ev.timestamp || "—"}</td>
                        <td className="mono">
                          {onSelectTransaction ? (
                            <button type="button" className="btn-link mono" onClick={() => onSelectTransaction(ev.transaction_ref)}>
                              {ev.transaction_ref}
                            </button>
                          ) : ev.transaction_ref}
                        </td>
                        <td>
                          <span className={`badge ${ev.direction === "incoming" ? "info" : "neutral"}`}>
                            {ev.direction}
                          </span>
                        </td>
                        <td className="mono">
                          <button type="button" className="btn-link mono" onClick={() => onSelectAccount(ev.counterparty_account_id)}>
                            {ev.counterparty_account_id}
                          </button>
                        </td>
                        <td>{ev.transaction_type || "—"}</td>
                        <td className="mono">
                          {ev.currency ? `${ev.currency} ` : ""}{formatScore(ev.amount, 2)}
                        </td>
                        <td>
                          {ev.indicators?.length > 0 ? (
                            <span className="badge elevated">{ev.indicators.join(", ")}</span>
                          ) : "—"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );
          })()}
        </div>
      )}

      {gsum.groups?.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Connected Groups</h3>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Group</th>
                  <th>Nodes</th>
                  <th>Edges</th>
                  <th>Txs</th>
                  <th>Volume</th>
                  <th>Repeats</th>
                  <th>Accounts</th>
                </tr>
              </thead>
              <tbody>
                {gsum.groups.slice(0, 12).map((g) => (
                  <tr key={g.group_id}>
                    <td className="mono">{g.group_id}</td>
                    <td className="mono">{g.node_count}</td>
                    <td className="mono">{g.edge_count}</td>
                    <td className="mono">{g.total_tx_count}</td>
                    <td className="mono">{formatNumber(g.total_volume, 2)}</td>
                    <td className="mono">{g.repeated_edge_count}</td>
                    <td>
                      <div className="chips">
                        {(g.sample_accounts || []).slice(0, 4).map((id) => (
                          <button type="button" key={id} className="chip" onClick={() => onSelectAccount(id)}>
                            {id}
                          </button>
                        ))}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}

