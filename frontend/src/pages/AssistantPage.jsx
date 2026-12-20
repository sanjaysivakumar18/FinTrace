import { useEffect, useMemo, useState } from "react";
import {
  fetchAlerts,
  fetchAssistantStatus,
  fetchGraphSummary,
  queryAssistant,
} from "../services/api.js";
import { EmptyState } from "../components/StateViews.jsx";

function sourceBadge(source) {
  if (source === "ollama_local") return { cls: "low", label: "Local LLM (Ollama)" };
  if (source === "deterministic_evidence_fallback") {
    return { cls: "info", label: "Deterministic Evidence" };
  }
  if (source === "refused_unsafe_query") return { cls: "high", label: "Blocked" };
  return { cls: "neutral", label: "No Matching Evidence" };
}

function buildSuggestedPrompts(txRef, compareTxRef, accountId) {
  const tx = txRef.trim();
  const cmp = compareTxRef.trim();
  const acc = accountId.trim();

  if (tx && cmp) {
    return [
      `Compare ${tx} and ${cmp}`,
      `Why was ${tx} flagged?`,
      `What evidence supports ${tx}'s risk score?`,
      `Which accounts are connected to ${tx}?`,
    ];
  }
  if (tx) {
    return [
      `Why was ${tx} flagged?`,
      `What evidence supports ${tx}'s risk score?`,
      `Which accounts are connected to ${tx}?`,
      "Summarize the highest-risk alerts",
    ];
  }
  if (acc) {
    return [
      `Explain ${acc}'s transaction behaviour`,
      `What graph indicators are linked to ${acc}?`,
      "Summarize the highest-risk alerts",
      "What are the strongest indicators of fraud?",
    ];
  }
  return [
    "Summarize the highest-risk alerts",
    "What are the strongest indicators of fraud?",
    "Which accounts show suspicious network patterns?",
    "Explain the risk distribution for this dataset",
  ];
}

export function AssistantPage({
  datasetId,
  refreshKey = 0,
  initialTxRef,
  initialAccountId,
  onSelectTransaction,
  onOpenAccount,
  onNavigate,
}) {
  const [status, setStatus] = useState(null);
  const [query, setQuery] = useState("");
  const [txRef, setTxRef] = useState(initialTxRef || "");
  const [compareTxRef, setCompareTxRef] = useState("");
  const [accountId, setAccountId] = useState(initialAccountId || "");
  const [txOptions, setTxOptions] = useState([]);
  const [accountOptions, setAccountOptions] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [messages, setMessages] = useState([]);

  useEffect(() => {
    fetchAssistantStatus().then(setStatus).catch(() => setStatus(null));
  }, [refreshKey]);

  useEffect(() => {
    setMessages([]);
    setError(null);
  }, [datasetId]);

  useEffect(() => {
    if (!datasetId) {
      setTxOptions([]);
      setAccountOptions([]);
      return;
    }
    let cancelled = false;
    Promise.allSettled([
      fetchAlerts(datasetId, { limit: 25 }),
      fetchGraphSummary(datasetId),
    ]).then(([alertsRes, graphRes]) => {
      if (cancelled) return;
      if (alertsRes.status === "fulfilled" && Array.isArray(alertsRes.value?.items)) {
        const refs = [];
        const seenAcc = new Set();
        for (const item of alertsRes.value.items) {
          if (item.transaction_ref) {
            refs.push({
              ref: item.transaction_ref,
              band: item.risk_band,
              score: item.combined_risk_score,
            });
          }
          if (item.origin_account_id) seenAcc.add(item.origin_account_id);
          if (item.destination_account_id) seenAcc.add(item.destination_account_id);
        }
        setTxOptions(refs);
        if (graphRes.status === "fulfilled" && graphRes.value?.available) {
          const inds = graphRes.value.indicators || [];
          for (const ind of inds) {
            if (ind.account_id) seenAcc.add(ind.account_id);
          }
        }
        setAccountOptions(Array.from(seenAcc).slice(0, 40));
      } else {
        setTxOptions([]);
        if (graphRes.status === "fulfilled" && graphRes.value?.available) {
          const accs = Array.from(
            new Set((graphRes.value.indicators || []).map((i) => i.account_id).filter(Boolean))
          );
          setAccountOptions(accs.slice(0, 40));
        } else {
          setAccountOptions([]);
        }
      }
    });
    return () => {
      cancelled = true;
    };
  }, [datasetId, refreshKey]);

  useEffect(() => {
    if (initialTxRef) setTxRef(initialTxRef);
  }, [initialTxRef]);

  useEffect(() => {
    if (initialAccountId) setAccountId(initialAccountId);
  }, [initialAccountId]);

  const suggestedPrompts = useMemo(
    () => buildSuggestedPrompts(txRef, compareTxRef, accountId),
    [txRef, compareTxRef, accountId]
  );

  if (!datasetId) {
    return (
      <EmptyState
        title="No Dataset Selected"
        message="Select an analyzed dataset to ask investigation questions."
        actionLabel="Open Datasets"
        onAction={() => onNavigate("datasets")}
      />
    );
  }

  async function submitQuestion(textOverride) {
    const text = (textOverride ?? query).trim();
    if (!text || loading) return;
    setError(null);
    setLoading(true);
    const activeContext = {
      txRef: txRef.trim() || null,
      compareTxRef: compareTxRef.trim() || null,
      accountId: accountId.trim() || null,
    };
    setMessages((prev) => [...prev, { role: "user", text, context: activeContext }]);
    if (!textOverride) setQuery("");

    try {
      const res = await queryAssistant(datasetId, {
        query: text,
        transaction_ref: activeContext.txRef,
        compare_transaction_ref: activeContext.compareTxRef,
        account_id: activeContext.accountId,
      });
      setMessages((prev) => [...prev, { role: "assistant", data: res }]);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleFormSubmit(e) {
    e.preventDefault();
    submitQuestion();
  }

  const ollamaOnline = Boolean(status?.ollama_available);

  return (
    <>
      <div className="card">
        <div className="card-header" style={{ marginBottom: 12 }}>
          <div>
            <h3 className="card-title">Investigation Context</h3>
            <p className="card-sub" style={{ margin: "2px 0 0" }}>
              {ollamaOnline
                ? "Local Ollama LLM active — answers are grounded strictly in backend records."
                : "Ollama offline — using deterministic evidence-based assistance from backend records (not an LLM)."}
            </p>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span className={`badge ${ollamaOnline ? "low" : "moderate"}`}>
              {ollamaOnline ? "Ollama Online" : "Ollama Offline"}
            </span>
            {ollamaOnline && status?.configured_model && (
              <span className="code-inline">{status.configured_model}</span>
            )}
            <span className="badge neutral">Local Only</span>
          </div>
        </div>

        <div className="form-row">
          <div className="field" style={{ flex: 1, minWidth: 160 }}>
            <label>Transaction Ref</label>
            <input
              className="input mono"
              list="assistant-tx-options"
              placeholder={txOptions[0]?.ref || "Select or enter tx ref"}
              value={txRef}
              onChange={(e) => setTxRef(e.target.value)}
            />
            <datalist id="assistant-tx-options">
              {txOptions.map((item) => (
                <option key={item.ref} value={item.ref}>
                  {item.band ? `${item.band.toUpperCase()} (${item.score ?? "—"})` : item.ref}
                </option>
              ))}
            </datalist>
          </div>

          <div className="field" style={{ flex: 1, minWidth: 160 }}>
            <label>Compare With</label>
            <input
              className="input mono"
              list="assistant-tx-options"
              placeholder="Optional second tx ref"
              value={compareTxRef}
              onChange={(e) => setCompareTxRef(e.target.value)}
            />
          </div>

          <div className="field" style={{ flex: 1, minWidth: 180 }}>
            <label>Account ID</label>
            <input
              className="input mono"
              list="assistant-account-options"
              placeholder={accountOptions[0] || "Select or enter account ID"}
              value={accountId}
              onChange={(e) => setAccountId(e.target.value)}
            />
            <datalist id="assistant-account-options">
              {accountOptions.map((acc) => (
                <option key={acc} value={acc} />
              ))}
            </datalist>
          </div>

          {(txRef || compareTxRef || accountId) && (
            <div className="field" style={{ alignSelf: "flex-end" }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setTxRef("");
                  setCompareTxRef("");
                  setAccountId("");
                }}
              >
                Clear Context
              </button>
            </div>
          )}
        </div>

        <div className="chips" style={{ marginTop: 12 }}>
          {suggestedPrompts.map((prompt) => (
            <button
              key={prompt}
              type="button"
              className="chip"
              disabled={loading}
              onClick={() => submitQuestion(prompt)}
            >
              {prompt}
            </button>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Investigation Log</h3>
          {messages.length > 0 && (
            <button type="button" className="btn btn-sm" onClick={() => setMessages([])}>
              Clear Log
            </button>
          )}
        </div>

        <div className="stack" style={{ marginBottom: 14 }}>
          {messages.length === 0 && !loading && !error && (
            <div
              style={{
                padding: "12px 14px",
                borderRadius: "var(--radius)",
                background: "rgba(255, 255, 255, 0.02)",
                border: "1px dashed var(--border)",
                color: "var(--text-secondary)",
                fontSize: 13,
              }}
            >
              Select a suggested question above or ask about flagged transactions, account behaviour, or risk evidence for this dataset.
            </div>
          )}

          {messages.map((m, idx) => {
            if (m.role === "user") {
              const ctx = m.context || {};
              return (
                <div
                  key={idx}
                  style={{
                    alignSelf: "flex-end",
                    maxWidth: "80%",
                    background: "var(--accent-dim)",
                    border: "1px solid rgba(56, 189, 248, 0.3)",
                    borderRadius: "var(--radius)",
                    padding: "10px 14px",
                  }}
                >
                  <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 4, flexWrap: "wrap" }}>
                    <span style={{ fontSize: 11, color: "#7dd3fc", fontWeight: 600 }}>Investigator</span>
                    {ctx.txRef && <span className="code-inline">Tx: {ctx.txRef}</span>}
                    {ctx.compareTxRef && <span className="code-inline">vs {ctx.compareTxRef}</span>}
                    {ctx.accountId && <span className="code-inline">Acct: {ctx.accountId}</span>}
                  </div>
                  <div>{m.text}</div>
                </div>
              );
            }

            const d = m.data;
            const sb = sourceBadge(d.answer_source);
            const isLlm = d.answer_source === "ollama_local";
            return (
              <div
                key={idx}
                style={{
                  alignSelf: "flex-start",
                  width: "100%",
                  background: "var(--bg-app)",
                  border: "1px solid var(--border)",
                  borderRadius: "var(--radius)",
                  padding: "14px 16px",
                }}
              >
                <div className="evidence-head" style={{ marginBottom: 8 }}>
                  <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
                    <span className={`badge ${sb.cls}`}>{sb.label}</span>
                    {isLlm && d.model_name && <span className="code-inline">{d.model_name}</span>}
                    {!isLlm && d.answer_source === "deterministic_evidence_fallback" && (
                      <span style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                        Generated directly from backend evidence (no LLM)
                      </span>
                    )}
                  </div>
                </div>

                <div style={{ whiteSpace: "pre-wrap", fontSize: 13.5, lineHeight: 1.55, color: "var(--text-primary)" }}>
                  {d.answer}
                </div>

                {d.evidence_refs?.length > 0 && (
                  <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid var(--border-subtle)" }}>
                    <div className="kv-label" style={{ marginBottom: 6 }}>
                      Evidence References ({d.evidence_refs.length})
                    </div>
                    <div className="stack" style={{ gap: 6 }}>
                      {d.evidence_refs.map((ref, rIdx) => (
                        <div
                          key={rIdx}
                          style={{
                            fontSize: 12,
                            color: "var(--text-secondary)",
                            display: "flex",
                            gap: 8,
                            flexWrap: "wrap",
                            alignItems: "center",
                          }}
                        >
                          <span className="badge neutral">{ref.ref_type}</span>
                          {ref.ref_type === "transaction_investigation" || ref.ref_type === "alert" ? (
                            <button
                              type="button"
                              className="btn-link mono"
                              onClick={() => onSelectTransaction(ref.ref_id)}
                            >
                              {ref.ref_id}
                            </button>
                          ) : ref.ref_type === "account_graph" ? (
                            <button
                              type="button"
                              className="btn-link mono"
                              onClick={() => onOpenAccount(ref.ref_id)}
                            >
                              {ref.ref_id}
                            </button>
                          ) : (
                            <span className="mono">{ref.ref_id}</span>
                          )}
                          <span>— {ref.summary}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })}

          {loading && <div className="banner info">Retrieving backend evidence...</div>}
          {error && <div className="banner error">{error}</div>}
        </div>

        <form onSubmit={handleFormSubmit} style={{ display: "flex", gap: 10 }}>
          <input
            className="input"
            style={{ flex: 1 }}
            maxLength={1000}
            placeholder="Ask about flagged transactions, account behaviour, or risk evidence..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            disabled={loading}
          />
          <button type="submit" className="btn btn-primary" disabled={loading || !query.trim()}>
            {loading ? "Analyzing..." : "Ask"}
          </button>
        </form>
      </div>
    </>
  );
}
