import { useEffect, useState } from "react";
import {
  fetchAlerts,
  fetchDashboardSummary,
  getDataset,
  getJob,
  startDatasetAnalysis,
  trainDatasetModel,
} from "../services/api.js";
import { HorizontalBarList } from "../components/Charts.jsx";
import { AccountNetworkPanel } from "../components/network/AccountNetworkPanel.jsx";
import {
  MlStatusBadge,
  RiskBadge,
  formatMlProbability,
  formatNumber,
  formatScore,
} from "../components/RiskBadge.jsx";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews.jsx";

const BAND_COLORS = {
  low: "#10b981",
  moderate: "#f59e0b",
  elevated: "#f97316",
  high: "#ef4444",
  unavailable: "#64748b",
  "not scored": "#475569",
};

const ANALYSIS_MODE_LABELS = {
  ml_and_graph: "ML + Graph",
  ml_only: "ML Only",
  graph_only: "Graph-Only Heuristic",
  profiling_only: "Profiling Only",
};

function formatScoreSource(sources) {
  if (!Array.isArray(sources) || sources.length === 0) return "";
  const hasMl = sources.includes("ml");
  const hasGraph = sources.includes("graph");
  if (hasMl && hasGraph) return "ML + Graph";
  if (hasMl) return "ML";
  if (hasGraph) return "Graph";
  return "";
}

export function DashboardPage({
  datasetId,
  refreshKey = 0,
  onNavigate,
  onSelectTransaction,
  onOpenAccount,
}) {
  const [state, setState] = useState({
    loading: Boolean(datasetId),
    refreshing: false,
    error: null,
    summary: null,
    datasetInfo: null,
    alerts: [],
    loadedDatasetId: null,
  });
  const [trainingMl, setTrainingMl] = useState(false);
  const [trainError, setTrainError] = useState(null);

  async function handleQuickTrainAndAnalyze() {
    if (!datasetId || trainingMl) return;
    const saved = state.datasetInfo?.saved_config;
    if (!saved) {
      onNavigate("datasets");
      return;
    }
    setTrainingMl(true);
    setTrainError(null);
    try {
      const tr = await trainDatasetModel(datasetId, { mode: "auto", calibration_method: "none" });
      const analyzeBody =
        saved.mode === "mapping" && saved.mapping_config
          ? { mapping_config: saved.mapping_config, model_run_path: tr.model_run_path }
          : { adapter_name: saved.adapter_name || "paysim", model_run_path: tr.model_run_path };
      const accepted = await startDatasetAnalysis(datasetId, analyzeBody);
      let job = await getJob(accepted.job_id);
      let attempts = 0;
      while (["queued", "running"].includes(job.status) && attempts < 40) {
        await new Promise((r) => setTimeout(r, 400));
        job = await getJob(accepted.job_id);
        attempts += 1;
      }
      if (job.status === "failed") {
        throw new Error(job.error || "Analysis failed after model training.");
      }
      await load(datasetId);
    } catch (err) {
      setTrainError(err?.message || "Failed to train model for this dataset.");
    } finally {
      setTrainingMl(false);
    }
  }

  async function load(targetDatasetId = datasetId, isCancelled = () => false) {
    if (!targetDatasetId) {
      if (!isCancelled()) {
        setState({
          loading: false,
          refreshing: false,
          error: null,
          summary: null,
          datasetInfo: null,
          alerts: [],
          loadedDatasetId: null,
        });
      }
      return;
    }
    setState((prev) => {
      const sameDataset = prev.loadedDatasetId === targetDatasetId;
      return {
        ...prev,
        loading: !sameDataset || !prev.summary,
        refreshing: sameDataset && Boolean(prev.summary),
        error: null,
        summary: sameDataset ? prev.summary : null,
        datasetInfo: sameDataset ? prev.datasetInfo : null,
        alerts: sameDataset ? prev.alerts : [],
      };
    });
    try {
      const [datasetInfo, summary, alertsRes] = await Promise.all([
        getDataset(targetDatasetId).catch(() => null),
        fetchDashboardSummary(targetDatasetId),
        fetchAlerts(targetDatasetId, { min_score: 25, limit: 8, offset: 0 }),
      ]);
      if (isCancelled()) return;
      setState({
        loading: false,
        refreshing: false,
        error: null,
        summary: summary && typeof summary === "object" ? summary : null,
        datasetInfo: datasetInfo && typeof datasetInfo === "object" ? datasetInfo : null,
        alerts: Array.isArray(alertsRes?.items) ? alertsRes.items : [],
        loadedDatasetId: targetDatasetId,
      });
    } catch (err) {
      if (isCancelled()) return;
      setState({
        loading: false,
        refreshing: false,
        error: err?.message || "Failed to load dashboard.",
        summary: null,
        datasetInfo: null,
        alerts: [],
        loadedDatasetId: targetDatasetId,
      });
    }
  }

  useEffect(() => {
    let cancelled = false;
    load(datasetId, () => cancelled);
    return () => {
      cancelled = true;
    };
  }, [datasetId, refreshKey]);

  if (!datasetId) {
    return (
      <EmptyState
        title="No Dataset Selected"
        message="Upload or select a dataset in Datasets to begin."
        actionLabel="Open Datasets"
        onAction={() => onNavigate("datasets")}
      />
    );
  }

  if (state.loading || (state.loadedDatasetId !== datasetId && !state.error)) {
    return <LoadingState message="Loading dashboard..." />;
  }

  if (state.error) {
    if (state.error.toLowerCase().includes("not been analyzed")) {
      return (
        <EmptyState
          title="Analysis Required"
          message="Run analysis on this dataset to populate metrics and alerts."
          actionLabel="Open Datasets"
          onAction={() => onNavigate("datasets")}
        />
      );
    }
    return <ErrorState title="Dashboard Unavailable" message={state.error} onRetry={() => load(datasetId)} />;
  }

  if (!state.summary) {
    return (
      <EmptyState
        title="Summary Unavailable"
        message="No dashboard summary returned for this dataset."
        actionLabel="Retry"
        onAction={() => load(datasetId)}
      />
    );
  }

  const s = state.summary;
  const riskBandCounts = s.risk_band_counts && typeof s.risk_band_counts === "object" ? s.risk_band_counts : {};
  const graphIndicatorCounts =
    s.graph_indicator_counts && typeof s.graph_indicator_counts === "object"
      ? s.graph_indicator_counts
      : {};
  const sliceRowCount = Number(s.slice_row_count) || 0;
  const investigatedCount = Number(s.total_investigated_rows) || 0;
  const unscoredCount =
    s.unscored_row_count !== undefined && s.unscored_row_count !== null
      ? Math.max(0, Number(s.unscored_row_count) || 0)
      : Math.max(0, sliceRowCount - investigatedCount);
  const derivedMode =
    s.analysis_mode ||
    (s.ml_model_name && s.graph_available
      ? "ml_and_graph"
      : s.ml_model_name
      ? "ml_only"
      : s.graph_available
      ? "graph_only"
      : "profiling_only");
  const analysisModeLabel = ANALYSIS_MODE_LABELS[derivedMode] || derivedMode.replaceAll("_", " ");

  const bandItems = ["high", "elevated", "moderate", "low", "unavailable"].map((band) => ({
    label: band,
    value: Number(riskBandCounts[band]) || 0,
    color: BAND_COLORS[band],
  }));
  if (unscoredCount > 0) {
    bandItems.push({
      label: "not scored",
      value: unscoredCount,
      color: BAND_COLORS["not scored"],
    });
  }

  const graphItems = Object.entries(graphIndicatorCounts).map(([name, count]) => ({
    label: name,
    value: Number(count) || 0,
    color: "#38bdf8",
  }));
  const totalIndicators = graphItems.reduce((acc, i) => acc + i.value, 0);
  const elevatedCount =
    (Number(riskBandCounts.moderate) || 0) +
    (Number(riskBandCounts.elevated) || 0) +
    (Number(riskBandCounts.high) || 0);

  const mlAvailable = Boolean(s.ml_model_name) && s.ml_available !== false;
  const mlMode = s.ml_mode || (mlAvailable ? "supervised" : "unavailable");
  const modelReg = s.model_registry || state.datasetInfo?.model_registry || null;
  const testMetrics = modelReg?.test_metrics || null;
  const graphFlaggedCount =
    s.graph_flagged_count !== undefined && s.graph_flagged_count !== null
      ? Number(s.graph_flagged_count) || 0
      : elevatedCount;

  return (
    <>
      {state.refreshing && (
        <div className="banner info" style={{ padding: "7px 12px" }}>
          Refreshing dashboard data...
        </div>
      )}

      <div className="card" style={{ padding: "12px 18px" }}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span className={`badge ${!mlAvailable ? "moderate" : mlMode === "unsupervised" ? "info" : "low"}`}>
              {!mlAvailable
                ? "ML MODEL NOT AVAILABLE"
                : mlMode === "unsupervised"
                ? "ANOMALY DETECTION ACTIVE"
                : "ML MODEL ACTIVE"}
            </span>
            <span style={{ fontSize: 12.5, color: "var(--text-primary)" }}>
              {mlAvailable ? (
                <>
                  <strong className="mono">{s.ml_model_name}</strong>
                  {" · "}
                  {mlMode === "unsupervised" ? "Unsupervised Anomaly Detection (Not a probability)" : "Supervised Fraud Classification"}
                  {" · "}
                  Dataset: <span className="mono">{s.dataset_name}</span>
                  {modelReg?.trained_at_utc ? ` · Trained: ${String(modelReg.trained_at_utc).slice(0, 19).replace("T", " ")} UTC` : ""}
                </>
              ) : (
                modelReg?.reason || "No compatible trained model is available for this dataset."
              )}
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            {mlAvailable && testMetrics && mlMode === "supervised" && (
              <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                PR-AUC: {testMetrics.pr_auc != null ? Number(testMetrics.pr_auc).toFixed(3) : "—"}
                {" · "}F1: {testMetrics.f1 != null ? Number(testMetrics.f1).toFixed(3) : "—"}
                {" · "}P/R: {testMetrics.precision != null ? Number(testMetrics.precision).toFixed(2) : "—"}/{testMetrics.recall != null ? Number(testMetrics.recall).toFixed(2) : "—"}
              </span>
            )}
            {!mlAvailable && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={trainingMl}
                onClick={handleQuickTrainAndAnalyze}
              >
                {trainingMl ? "Training & Analyzing..." : "Train Model"}
              </button>
            )}
          </div>
        </div>
        {trainError && (
          <div className="banner error" style={{ marginTop: 10, padding: "6px 10px" }}>
            {trainError}
          </div>
        )}
      </div>

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">Transactions</div>
          <div className="kpi-value">{formatNumber(s.slice_row_count)}</div>
          <div className="kpi-meta mono">
            {s.dataset_name || "—"}
            {state.datasetInfo?.has_validation ? " · Validated" : ""}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            {!mlAvailable
              ? "ML ANALYSIS UNAVAILABLE"
              : mlMode === "unsupervised"
              ? "Anomalies Detected"
              : "Predicted Fraud (ML)"}
          </div>
          <div
            className="kpi-value"
            style={{
              color: mlAvailable && s.ml_flagged_count > 0 ? "#fcd34d" : "var(--text-primary)",
              fontSize: mlAvailable ? undefined : 22,
            }}
          >
            {mlAvailable ? formatNumber(s.ml_flagged_count) : "N/A"}
          </div>
          <div className="kpi-meta">
            {!mlAvailable
              ? "No compatible trained model is available for this dataset."
              : mlMode === "unsupervised"
              ? `of ${formatNumber(s.total_investigated_rows)} reviewed · Unsupervised (${s.ml_model_name})`
              : `of ${formatNumber(s.total_investigated_rows)} reviewed · Supervised (${s.ml_model_name})`}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            {!mlAvailable && s.graph_available ? "GRAPH RISK FLAGGED" : "Priority Alerts"}
          </div>
          <div className="kpi-value">{formatNumber(!mlAvailable && s.graph_available ? graphFlaggedCount : elevatedCount)}</div>
          <div className="kpi-meta">
            {!mlAvailable && s.graph_available
              ? "Graph heuristic triage · Not an ML probability"
              : "Moderate or higher"}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">Graph Indicators</div>
          <div className="kpi-value">{s.graph_available ? formatNumber(totalIndicators) : "N/A"}</div>
          <div className="kpi-meta">
            {s.graph_available
              ? `${formatNumber(s.graph_group_count)} groups`
              : "Unavailable"}
          </div>
        </div>
      </div>

      <AccountNetworkPanel
        datasetId={datasetId}
        refreshKey={refreshKey}
        onSelectTransaction={onSelectTransaction}
        onOpenAccount={onOpenAccount}
        onOpenFullGraph={() => onNavigate("graph")}
      />

      <div className="two-col">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Risk Distribution</h3>
              <p className="card-sub">
                {formatNumber(investigatedCount)} of {formatNumber(sliceRowCount)} scored
                {unscoredCount > 0 ? ` · ${formatNumber(unscoredCount)} not scored` : ""}
              </p>
            </div>
            <span className="badge info">{analysisModeLabel}</span>
          </div>
          <HorizontalBarList items={bandItems} />
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Graph Indicators</h3>
            <button type="button" className="btn btn-sm" onClick={() => onNavigate("graph")}>
              Open Graph
            </button>
          </div>
          {s.graph_available ? (
            <HorizontalBarList items={graphItems} emptyMessage="No indicators triggered." />
          ) : (
            <div className="banner warn">Graph analysis unavailable.</div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Priority Alerts</h3>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate("alerts")}>
            View All
          </button>
        </div>

        {state.alerts.length === 0 ? (
          <p className="card-sub">No moderate, elevated, or high-risk alerts in scored sample.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Tx Ref</th>
                  <th>Accounts</th>
                  <th>ML</th>
                  <th>Probability</th>
                  <th>Graph</th>
                  <th>Risk Score</th>
                  <th>Band</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {state.alerts.map((item) => {
                  const ml = item?.ml_prediction || null;
                  const gv = item?.graph_evidence || null;
                  const rs = item?.risk_score || null;
                  return (
                    <tr key={item.transaction_ref} className="clickable" onClick={() => onSelectTransaction(item.transaction_ref)}>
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
                        ) : "—"}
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
                        ) : "—"}
                      </td>
                      <td>
                        <MlStatusBadge ml={ml} />
                      </td>
                      <td className="mono">{formatMlProbability(ml)}</td>
                      <td className="mono">
                        {gv?.available ? (
                          <>
                            {Array.isArray(gv.indicators) ? gv.indicators.length : 0}
                            {Array.isArray(gv.indicators) && gv.indicators.length > 0 && rs?.risk_band && ["moderate", "elevated", "high"].includes(rs.risk_band) && (
                              <span className="badge elevated" style={{ marginLeft: 6, fontSize: 10 }}>
                                Graph Risk Flagged
                              </span>
                            )}
                          </>
                        ) : "N/A"}
                      </td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {rs?.available ? (
                          <>
                            {formatScore(rs.combined_risk_score, 2)} / 100
                            {formatScoreSource(rs.available_sources) && (
                              <span style={{ color: "var(--text-muted)", fontWeight: 400, marginLeft: 6, fontSize: 11 }}>
                                {formatScoreSource(rs.available_sources)}
                              </span>
                            )}
                          </>
                        ) : "—"}
                      </td>
                      <td><RiskBadge band={rs?.risk_band} /></td>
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
      </div>
    </>
  );
}
