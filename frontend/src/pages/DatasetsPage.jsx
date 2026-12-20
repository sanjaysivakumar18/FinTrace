import { useEffect, useRef, useState } from "react";
import {
  fetchModelMonitoring,
  getDataset,
  getJob,
  listJobs,
  startDatasetAnalysis,
  validateDataset,
} from "../services/api.js";
import { DatasetUploadCard } from "../components/DatasetUploadCard.jsx";
import { formatNumber, formatScore } from "../components/RiskBadge.jsx";

const EMPTY_MAPPING_TEXT = "";

const MAPPING_STORAGE_PREFIX = "fraudmind_mapping_draft:";
const PAYSIM_REQUIRED_COLS = [
  "step",
  "type",
  "amount",
  "nameOrig",
  "oldbalanceOrg",
  "nameDest",
  "isFraud",
];

function isPaySimCompatible(res) {
  if (typeof res?.is_paysim_compatible === "boolean") return res.is_paysim_compatible;
  const cols = new Set((res?.inspection_report?.columns || []).map((c) => c.name));
  return PAYSIM_REQUIRED_COLS.every((col) => cols.has(col));
}

function getDraftStorage() {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function loadSavedMappingDraft(datasetId) {
  if (!datasetId) return null;
  try {
    const store = getDraftStorage();
    return store ? store.getItem(`${MAPPING_STORAGE_PREFIX}${datasetId}`) : null;
  } catch {
    return null;
  }
}

function saveMappingDraft(datasetId, text) {
  if (!datasetId) return;
  try {
    const store = getDraftStorage();
    if (store) store.setItem(`${MAPPING_STORAGE_PREFIX}${datasetId}`, text);
  } catch {
    // Ignore storage errors in restricted environments
  }
}

function clearMappingDraft(datasetId) {
  if (!datasetId) return;
  try {
    const store = getDraftStorage();
    if (store) store.removeItem(`${MAPPING_STORAGE_PREFIX}${datasetId}`);
  } catch {
    // Ignore storage errors in restricted environments
  }
}

function formatSuggestedConfig(cfg) {
  if (!cfg || typeof cfg !== "object") return EMPTY_MAPPING_TEXT;
  return JSON.stringify({ ...cfg, confirmed: false }, null, 2);
}

function inspectMappingJson(text, availableColumns = null) {
  try {
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return { valid: false, confirmed: false, error: "Must be a JSON object." };
    }
    if (parsed.mapping_config && !parsed.column_map) {
      return {
        valid: false,
        confirmed: false,
        error: "Paste the mapping object itself, without an outer mapping_config wrapper.",
      };
    }
    const confirmed = parsed.confirmed === true;
    const hasName = typeof parsed.dataset_name === "string" && parsed.dataset_name.trim().length > 0;
    const hasAmount =
      parsed.column_map &&
      typeof parsed.column_map === "object" &&
      !Array.isArray(parsed.column_map) &&
      typeof parsed.column_map.amount === "string" &&
      parsed.column_map.amount.trim().length > 0;
    if (!hasName || !hasAmount) {
      return {
        valid: false,
        confirmed,
        parsed,
        error: "Requires dataset_name and column_map.amount.",
      };
    }
    if (Array.isArray(availableColumns) && availableColumns.length > 0) {
      const colSet = new Set(availableColumns);
      const missing = [];
      for (const [canonical, source] of Object.entries(parsed.column_map)) {
        if (typeof source !== "string" || !colSet.has(source)) {
          missing.push(`${canonical} -> ${source}`);
        }
      }
      for (const extra of parsed.explicit_extra_features || []) {
        if (!colSet.has(extra)) missing.push(`extra:${extra}`);
      }
      for (const excl of parsed.explicit_leakage_exclusions || []) {
        if (!colSet.has(excl)) missing.push(`exclude:${excl}`);
      }
      if (missing.length > 0) {
        return {
          valid: false,
          confirmed,
          parsed,
          error: `Column(s) not found in dataset: ${missing.join(", ")}`,
        };
      }
    }
    return { valid: true, confirmed, parsed, error: null };
  } catch (err) {
    return { valid: false, confirmed: false, error: err.message };
  }
}

export function DatasetsPage({
  datasets,
  activeDatasetId,
  statusInfo,
  onSelectDataset,
  onRefreshDatasets,
  onNavigate,
}) {
  const [detail, setDetail] = useState(null);
  const [detailError, setDetailError] = useState(null);

  // Mapping / adapter config
  const adapters = statusInfo?.registered_adapters || ["paysim"];
  const models = statusInfo?.available_models || [];
  const [mode, setMode] = useState("mapping");
  const [adapterName, setAdapterName] = useState(adapters[0] || "paysim");
  const [mappingText, setMappingText] = useState(EMPTY_MAPPING_TEXT);
  const [modelRunPath, setModelRunPath] = useState("");
  const userSelectedModelRef = useRef(false);
  const [detailReadyForId, setDetailReadyForId] = useState("");
  const [nrows, setNrows] = useState("25000");
  const [maxInvRows, setMaxInvRows] = useState("40");
  const [maxNodes, setMaxNodes] = useState("20000");

  const [validationResult, setValidationResult] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [validating, setValidating] = useState(false);
  const [trainResult, setTrainResult] = useState(null);
  const [showAdvancedJson, setShowAdvancedJson] = useState(false);
  const [monitoring, setMonitoring] = useState(null);

  const [activeJob, setActiveJob] = useState(null);
  const [jobs, setJobs] = useState([]);

  useEffect(() => {
    if (userSelectedModelRef.current || detailReadyForId !== activeDatasetId) return;
    if (mode === "mapping") {
      setModelRunPath("");
    } else if (models.length > 0 && !modelRunPath && !detail?.saved_config) {
      setModelRunPath(models[0]);
    }
  }, [models, mode, detailReadyForId, activeDatasetId, detail]);

  useEffect(() => {
    if (!activeDatasetId) {
      setDetail(null);
      setDetailReadyForId("");
      setMappingText(EMPTY_MAPPING_TEXT);
      setMode("mapping");
      setModelRunPath("");
      userSelectedModelRef.current = false;
      return;
    }
    let cancelled = false;
    setDetailError(null);
    setValidationResult(null);
    setTrainResult(null);
    setActionError(null);
    setDetailReadyForId("");
    userSelectedModelRef.current = false;

    const draft = loadSavedMappingDraft(activeDatasetId);
    setMonitoring(null);
    fetchModelMonitoring(activeDatasetId).then(setMonitoring).catch(() => setMonitoring(null));
    getDataset(activeDatasetId)
      .then((res) => {
        if (cancelled) return;
        setDetail(res);
        const cols = (res?.inspection_report?.columns || []).map((c) => c.name);
        const suggestedCfg =
          res?.suggested_mapping_config || res?.inspection_report?.suggested_mapping_config || null;
        const suggestedText = formatSuggestedConfig(suggestedCfg);
        const validDraft =
          draft && inspectMappingJson(draft, cols).valid ? draft : null;
        if (draft && !validDraft) {
          clearMappingDraft(activeDatasetId);
        }

        const saved = res?.saved_config;
        if (saved && saved.mode === "mapping" && saved.mapping_config) {
          const savedText = JSON.stringify(
            { ...saved.mapping_config, confirmed: saved.mapping_config.confirmed === true },
            null,
            2
          );
          setMode("mapping");
          setMappingText(savedText);
          clearMappingDraft(activeDatasetId);
          const regModel = res?.model_registry?.status === "active" ? res.model_registry.model_run_path : null;
          setModelRunPath(saved.model_run_path || regModel || "__auto__");
          userSelectedModelRef.current = true;
        } else if (saved && saved.mode === "adapter" && saved.adapter_name) {
          setMode("adapter");
          setAdapterName(saved.adapter_name);
          setMappingText(validDraft || suggestedText);
          setModelRunPath(saved.model_run_path || "");
          userSelectedModelRef.current = true;
        } else if (res?.validation_adapter_name === "generic_config") {
          setMode("mapping");
          setMappingText(validDraft || suggestedText);
          const regModel = res?.model_registry?.status === "active" ? res.model_registry.model_run_path : null;
          setModelRunPath(regModel || "__auto__");
          userSelectedModelRef.current = true;
        } else if (isPaySimCompatible(res)) {
          setMode("adapter");
          setAdapterName(adapters[0] || "paysim");
          setMappingText(validDraft || suggestedText);
          setModelRunPath(models[0] || "");
        } else {
          setMode("mapping");
          setMappingText(validDraft || suggestedText);
          setModelRunPath("__auto__");
          userSelectedModelRef.current = true;
        }
        setDetailReadyForId(activeDatasetId);
      })
      .catch((err) => {
        if (cancelled) return;
        setDetailError(err.message);
        setMappingText(EMPTY_MAPPING_TEXT);
        setDetailReadyForId(activeDatasetId);
      });
    return () => {
      cancelled = true;
    };
  }, [activeDatasetId]);

  useEffect(() => {
    listJobs().then(setJobs).catch(() => {});
  }, []);

  // Poll active background job until completed or failed.
  useEffect(() => {
    if (!activeJob || !["queued", "running"].includes(activeJob.status)) return undefined;
    const timer = setInterval(async () => {
      try {
        const updated = await getJob(activeJob.job_id);
        setActiveJob(updated);
        if (["completed", "failed"].includes(updated.status)) {
          await onRefreshDatasets();
          if (updated.status === "completed" && updated.dataset_id === activeDatasetId) {
            clearMappingDraft(activeDatasetId);
            const refreshed = await getDataset(activeDatasetId);
            setDetail(refreshed);
            fetchModelMonitoring(activeDatasetId).then(setMonitoring).catch(() => {});
          }
          const allJobs = await listJobs();
          setJobs(allJobs);
        }
      } catch (err) {
        setActionError(`Job polling failed: ${err.message}`);
        clearInterval(timer);
      }
    }, 1200);
    return () => clearInterval(timer);
  }, [activeJob, onRefreshDatasets]);

  function updateMappingText(nextText) {
    setMappingText(nextText);
    saveMappingDraft(activeDatasetId, nextText);
  }

  const availableColumns = (detail?.inspection_report?.columns || []).map((c) => c.name);

  function handleToggleConfirmed(checked) {
    const status = inspectMappingJson(mappingText, availableColumns);
    if (!status.valid || !status.parsed) {
      setActionError(status.error || "Fix invalid mapping JSON before confirming.");
      return;
    }
    setActionError(null);
    const updated = { ...status.parsed, confirmed: Boolean(checked) };
    updateMappingText(JSON.stringify(updated, null, 2));
  }

  function buildAdapterBody() {
    if (mode === "adapter") {
      return { adapter_name: adapterName };
    }
    const status = inspectMappingJson(mappingText, availableColumns);
    if (!status.parsed) {
      throw new Error(`Invalid JSON mapping config: ${status.error}`);
    }
    if (status.error) {
      throw new Error(status.error);
    }
    return {
      mapping_config: {
        ...status.parsed,
        confirmed: status.parsed.confirmed === true,
      },
    };
  }

  async function handleValidate() {
    if (!activeDatasetId) return;
    if (detailReadyForId !== activeDatasetId) {
      setActionError("Dataset configuration is still loading. Please wait.");
      return;
    }
    setValidating(true);
    setActionError(null);
    setValidationResult(null);
    try {
      const body = {
        ...buildAdapterBody(),
        ...(nrows ? { nrows: Number(nrows) } : {}),
        auto_train: true,
      };
      const res = await validateDataset(activeDatasetId, body);
      setValidationResult(res);
      if (res?.trained_model) {
        setTrainResult(res.trained_model);
        userSelectedModelRef.current = true;
        setModelRunPath(res.trained_model.model_run_path);
      } else if (res?.training_error) {
        setActionError(res.training_error);
      }
      if (res?.validation_report?.is_valid) {
        clearMappingDraft(activeDatasetId);
        const refreshed = await getDataset(activeDatasetId);
        setDetail(refreshed);
        if (refreshed?.saved_config?.mode === "mapping" && refreshed.saved_config.mapping_config) {
          setMappingText(
            JSON.stringify(
              {
                ...refreshed.saved_config.mapping_config,
                confirmed: refreshed.saved_config.mapping_config.confirmed === true,
              },
              null,
              2
            )
          );
        }
      }
      await onRefreshDatasets();
      fetchModelMonitoring(activeDatasetId).then(setMonitoring).catch(() => {});
    } catch (err) {
      setActionError(err.message);
    } finally {
      setValidating(false);
    }
  }

  async function handleAnalyze() {
    if (!activeDatasetId) return;
    if (detailReadyForId !== activeDatasetId) {
      setActionError("Dataset configuration is still loading. Please wait.");
      return;
    }
    setActionError(null);
    try {
      const isAutoModel = modelRunPath === "__auto__";
      const body = {
        ...buildAdapterBody(),
        model_run_path: isAutoModel ? null : (modelRunPath || null),
        auto_train_if_missing: isAutoModel,
        nrows: nrows ? Number(nrows) : null,
        max_investigation_rows: Number(maxInvRows) || 40,
        max_graph_nodes: Number(maxNodes) || 20000,
      };
      const accepted = await startDatasetAnalysis(activeDatasetId, body);
      const jobState = await getJob(accepted.job_id);
      setActiveJob(jobState);
      const allJobs = await listJobs();
      setJobs(allJobs);
    } catch (err) {
      setActionError(err.message);
    }
  }

  const insp = detail?.inspection_report;

  return (
    <>
      <DatasetUploadCard
        statusInfo={statusInfo}
        onRefreshDatasets={onRefreshDatasets}
        onSelectDataset={onSelectDataset}
      />

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Datasets ({datasets.length})</h3>
          <button type="button" className="btn btn-sm" onClick={onRefreshDatasets}>Refresh</button>
        </div>
        {datasets.length === 0 ? (
          <p className="card-sub">No datasets uploaded.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Dataset ID</th>
                  <th>Filename</th>
                  <th>Format</th>
                  <th>Size</th>
                  <th>Validated</th>
                  <th>Analyzed</th>
                  <th>Mode</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {datasets.map((ds) => (
                  <tr
                    key={ds.dataset_id}
                    className="clickable"
                    style={ds.dataset_id === activeDatasetId ? { background: "var(--accent-dim)" } : undefined}
                    onClick={() => onSelectDataset(ds.dataset_id)}
                  >
                    <td className="mono">{ds.dataset_id}</td>
                    <td>{ds.original_filename}</td>
                    <td><span className="badge neutral">{ds.stored_format}</span></td>
                    <td className="mono">{(ds.size_bytes / (1024 * 1024)).toFixed(2)} MB</td>
                    <td>{ds.has_validation ? <span className="badge low">Yes</span> : <span className="badge neutral">No</span>}</td>
                    <td>{ds.has_analysis ? <span className="badge low">Yes</span> : <span className="badge neutral">No</span>}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{ds.recommended_mode || "—"}</td>
                    <td>
                      <button type="button" className="btn btn-sm">
                        {ds.dataset_id === activeDatasetId ? "Selected" : "Select"}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {activeDatasetId && (
        <div className="two-col">
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Schema Inspection</h3>
              <span className="mono card-sub" style={{ margin: 0 }}>{activeDatasetId}</span>
            </div>
            {detailError && <div className="banner error">{detailError}</div>}
            {insp ? (
              <>
                {insp.conflicts_requiring_confirmation && Object.keys(insp.conflicts_requiring_confirmation).length > 0 && (
                  <div className="banner warn" style={{ marginBottom: 12 }}>
                    <strong>Mapping conflicts:</strong>{" "}
                    <span className="mono">{JSON.stringify(insp.conflicts_requiring_confirmation)}</span>
                  </div>
                )}
                <div className="table-wrap" style={{ maxHeight: 280, overflowY: "auto" }}>
                  <table>
                    <thead>
                      <tr>
                        <th>Column</th>
                        <th>Type</th>
                        <th>Null %</th>
                        <th>Unique</th>
                        <th>Flags</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(insp.columns || []).map((c) => (
                        <tr key={c.name}>
                          <td className="mono">{c.name}</td>
                          <td className="mono" style={{ fontSize: 11.5 }}>{c.dtype}</td>
                          <td className="mono">{(c.null_rate * 100).toFixed(1)}%</td>
                          <td className="mono">{formatNumber(c.unique_count)}</td>
                          <td>
                            {c.is_binary_01 && <span className="badge info">0/1</span>}{" "}
                            {c.has_negative_values && <span className="badge moderate">neg</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <p className="card-sub">Loading schema...</p>
            )}
          </div>

          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Validation &amp; Analysis</h3>
            </div>

            <div className="stack">
              <div className="form-row">
                <div className="field">
                  <label>Mode</label>
                  <select className="select" value={mode} onChange={(e) => setMode(e.target.value)}>
                    <option value="adapter">Adapter</option>
                    <option value="mapping">Custom JSON</option>
                  </select>
                </div>

                {mode === "adapter" ? (
                  <div className="field">
                    <label>Adapter</label>
                    <select className="select" value={adapterName} onChange={(e) => setAdapterName(e.target.value)}>
                      {adapters.map((a) => (
                        <option key={a} value={a}>{a}</option>
                      ))}
                    </select>
                  </div>
                ) : null}

                <div className="field" style={{ flex: 1, minWidth: 180 }}>
                  <label>Model</label>
                  <select
                    className="select"
                    value={modelRunPath}
                    onChange={(e) => {
                      userSelectedModelRef.current = true;
                      setModelRunPath(e.target.value);
                    }}
                  >
                    <option value="__auto__">Auto (Train / Use Dataset Model)</option>
                    <option value="">None (Graph-Only)</option>
                    {models.map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </div>
              </div>

              {mode === "mapping" && (() => {
                const mappingStatus = inspectMappingJson(mappingText, availableColumns);
                const suggestedCfg =
                  detail?.suggested_mapping_config || detail?.inspection_report?.suggested_mapping_config || null;
                const conflicts = detail?.inspection_report?.conflicts_requiring_confirmation || {};
                const unresolvedConflicts = Object.entries(conflicts).filter(([field]) => {
                  const mapped = mappingStatus.parsed?.column_map?.[field];
                  return !mapped || !availableColumns.includes(mapped);
                });
                const isPersisted =
                  detail?.saved_config?.mode === "mapping" &&
                  detail?.saved_config?.mapping_config?.confirmed === true &&
                  mappingStatus.confirmed &&
                  mappingStatus.valid;
                const mappedEntries = Object.entries(mappingStatus.parsed?.column_map || {});
                const extraList = mappingStatus.parsed?.explicit_extra_features || [];
                return (
                  <div className="field">
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
                      <label htmlFor="custom-mapping-json" style={{ margin: 0 }}>Automatic Column Mapping</label>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        {mappingStatus.error ? (
                          <span className="badge high">Invalid Mapping</span>
                        ) : isPersisted ? (
                          <span className="badge low">Confirmed (Saved)</span>
                        ) : mappingStatus.confirmed ? (
                          <span className="badge low">Confirmed</span>
                        ) : (
                          <span className="badge moderate">Suggested (Unconfirmed)</span>
                        )}
                        {suggestedCfg && (
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              setActionError(null);
                              updateMappingText(formatSuggestedConfig(suggestedCfg));
                            }}
                          >
                            Reset
                          </button>
                        )}
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => setShowAdvancedJson((v) => !v)}
                        >
                          {showAdvancedJson ? "Hide JSON" : "Advanced JSON"}
                        </button>
                        <label style={{ display: "inline-flex", alignItems: "center", gap: 6, margin: 0, cursor: mappingStatus.valid ? "pointer" : "not-allowed", fontSize: 12 }}>
                          <input
                            type="checkbox"
                            checked={mappingStatus.valid && mappingStatus.confirmed}
                            disabled={!mappingStatus.valid}
                            onChange={(e) => handleToggleConfirmed(e.target.checked)}
                          />
                          Confirm mapping
                        </label>
                      </div>
                    </div>
                    {unresolvedConflicts.length > 0 && (
                      <div className="banner warn" style={{ padding: "6px 10px", fontSize: 12 }}>
                        Manual selection needed for ambiguous field(s):{" "}
                        <span className="mono">
                          {unresolvedConflicts.map(([k, v]) => `${k} (${v.join(" / ")})`).join(", ")}
                        </span>
                      </div>
                    )}
                    {!showAdvancedJson && mappedEntries.length > 0 && (
                      <div className="kv-grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(165px, 1fr))", gap: 8 }}>
                        {mappedEntries.map(([canon, src]) => (
                          <div key={canon} className="kv-item" style={{ padding: "7px 10px" }}>
                            <div className="kv-label">{canon.replaceAll("_", " ")}</div>
                            <div className="mono" style={{ fontSize: 12, marginTop: 2 }}>{src}</div>
                          </div>
                        ))}
                        {extraList.length > 0 && (
                          <div className="kv-item" style={{ padding: "7px 10px" }}>
                            <div className="kv-label">Extra Features</div>
                            <div className="mono" style={{ fontSize: 11.5, marginTop: 2 }}>{extraList.join(", ")}</div>
                          </div>
                        )}
                      </div>
                    )}
                    {(showAdvancedJson || Boolean(mappingStatus.error) || unresolvedConflicts.length > 0) && (
                      <textarea
                        id="custom-mapping-json"
                        className="textarea"
                        value={mappingText}
                        onChange={(e) => updateMappingText(e.target.value)}
                      />
                    )}
                    {mappingStatus.error && (
                      <div className="banner error" style={{ padding: "6px 10px", fontSize: 12 }}>
                        {mappingStatus.error}
                      </div>
                    )}
                  </div>
                );
              })()}

              <div className="form-row">
                <div className="field">
                  <label>Row Limit</label>
                  <input className="input mono" type="number" min="10" value={nrows} onChange={(e) => setNrows(e.target.value)} style={{ width: 120 }} />
                </div>
                <div className="field">
                  <label>Sample Size</label>
                  <input className="input mono" type="number" min="1" max="500" value={maxInvRows} onChange={(e) => setMaxInvRows(e.target.value)} style={{ width: 110 }} />
                </div>
                <div className="field">
                  <label>Max Nodes</label>
                  <input className="input mono" type="number" min="100" max="100000" value={maxNodes} onChange={(e) => setMaxNodes(e.target.value)} style={{ width: 120 }} />
                </div>
              </div>

              <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={validating || detailReadyForId !== activeDatasetId}
                  onClick={handleValidate}
                >
                  {validating ? "Validating..." : "Validate & Prepare ML"}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={detailReadyForId !== activeDatasetId || (activeJob && ["queued", "running"].includes(activeJob.status))}
                  onClick={handleAnalyze}
                >
                  {activeJob && ["queued", "running"].includes(activeJob.status)
                    ? "Running..."
                    : "Run Analysis"}
                </button>
              </div>

              {actionError && <div className="banner error">{actionError}</div>}

              {trainResult && (
                <div className="banner ok">
                  <strong>Model Trained</strong> · <span className="mono">{trainResult.selected_model_name}</span> ({trainResult.training_mode})
                  {" · "}Saved: <span className="mono">{trainResult.model_run_path}</span>
                  {trainResult.test_metrics?.pr_auc != null && (
                    <span> · Test PR-AUC: <span className="mono">{Number(trainResult.test_metrics.pr_auc).toFixed(3)}</span></span>
                  )}
                  {trainResult.warnings?.length > 0 && (
                    <div style={{ marginTop: 4, fontSize: 11.5, color: "var(--text-secondary)" }}>
                      {trainResult.warnings.join(" ")}
                    </div>
                  )}
                </div>
              )}

              {validationResult && (
                <div className={`banner ${validationResult.validation_report.is_valid ? "ok" : "error"}`}>
                  <strong>{validationResult.validation_report.is_valid ? "Valid" : "Invalid"}</strong>{" "}
                  · {formatNumber(validationResult.validation_report.row_count)} rows · Graph:{" "}
                  {validationResult.capabilities.can_run_graph_analysis ? "Yes" : "No"}
                </div>
              )}

              {activeJob && (
                <div className={`banner ${activeJob.status === "failed" ? "error" : activeJob.status === "completed" ? "ok" : "info"}`}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                    <span>
                      <strong className="mono">{activeJob.job_id}</strong> · {activeJob.status.toUpperCase()}
                      {activeJob.runtime_seconds != null ? ` · ${activeJob.runtime_seconds}s` : ""}
                    </span>
                    {activeJob.status === "completed" && (
                      <button type="button" className="btn btn-sm" onClick={() => onNavigate("dashboard")}>
                        View Dashboard
                      </button>
                    )}
                  </div>
                  {activeJob.status === "completed" && activeJob.summary && (
                    <div style={{ marginTop: 6, fontSize: 12, color: "var(--text-secondary)" }}>
                      ML: {activeJob.summary.ml_model_name ? activeJob.summary.ml_model_name : "Unavailable (no model selected)"}
                      {" · "}
                      Graph: {activeJob.summary.graph_available ? "Available" : "Unavailable"}
                    </div>
                  )}
                  {activeJob.error && <div style={{ marginTop: 6 }}>{activeJob.error}</div>}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {monitoring && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Model Monitoring &amp; Drift</h3>
              <p className="card-sub">{monitoring.drift_note}</p>
            </div>
            <span className={`badge ${monitoring.model_status === "active" ? "low" : "moderate"}`}>
              {monitoring.model_status}
            </span>
          </div>

          <div className="kv-grid" style={{ marginBottom: 14 }}>
            <div className="kv-item">
              <div className="kv-label">Model</div>
              <div className="kv-val mono">{monitoring.model_name || "None"}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Mode</div>
              <div className="kv-val mono">{monitoring.training_mode}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Predictions (Flagged / Total)</div>
              <div className="kv-val mono">
                {formatNumber(monitoring.prediction_distribution?.flagged_count || 0)} / {formatNumber(monitoring.prediction_distribution?.total_investigated || 0)}
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Drift Status</div>
              <div className="kv-val mono">{monitoring.drift_status}</div>
            </div>
          </div>

          {monitoring.evaluation_history?.length > 0 && (
            <div className="table-wrap" style={{ marginBottom: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>Split</th>
                    <th>Rows</th>
                    <th>PR-AUC</th>
                    <th>F1</th>
                    <th>Precision</th>
                    <th>Recall</th>
                  </tr>
                </thead>
                <tbody>
                  {monitoring.evaluation_history.map((ev) => (
                    <tr key={ev.split}>
                      <td className="mono">{ev.split}</td>
                      <td className="mono">{formatNumber(ev.row_count)}</td>
                      <td className="mono">{ev.pr_auc != null ? formatScore(ev.pr_auc, 3) : "—"}</td>
                      <td className="mono">{ev.f1 != null ? formatScore(ev.f1, 3) : "—"}</td>
                      <td className="mono">{ev.precision != null ? formatScore(ev.precision, 3) : "—"}</td>
                      <td className="mono">{ev.recall != null ? formatScore(ev.recall, 3) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {monitoring.feature_drift?.length > 0 && (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Feature</th>
                    <th>Baseline Mean</th>
                    <th>Current Mean</th>
                    <th>Std Shift</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {monitoring.feature_drift.map((fd) => (
                    <tr key={fd.feature}>
                      <td className="mono">{fd.feature}</td>
                      <td className="mono">{fd.baseline?.mean != null ? formatScore(fd.baseline.mean, 2) : "—"}</td>
                      <td className="mono">{fd.current?.mean != null ? formatScore(fd.current.mean, 2) : "—"}</td>
                      <td className="mono">{fd.standardized_shift != null ? formatScore(fd.standardized_shift, 3) : "—"}</td>
                      <td>
                        <span className={`badge ${fd.drift_level === "elevated_shift" ? "elevated" : fd.drift_level === "moderate_shift" ? "moderate" : fd.drift_level === "stable" ? "low" : "neutral"}`}>
                          {fd.drift_level}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {jobs.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Recent Jobs</h3>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Dataset</th>
                  <th>Status</th>
                  <th>Rows</th>
                  <th>Duration</th>
                  <th>Created</th>
                </tr>
              </thead>
              <tbody>
                {jobs.slice(0, 8).map((j) => (
                  <tr key={j.job_id}>
                    <td className="mono">{j.job_id}</td>
                    <td className="mono">{j.dataset_id}</td>
                    <td>
                      <span className={`badge ${j.status === "completed" ? "low" : j.status === "failed" ? "high" : "info"}`}>
                        {j.status}
                      </span>
                    </td>
                    <td className="mono">{j.slice_row_count ? formatNumber(j.slice_row_count) : "—"}</td>
                    <td className="mono">{j.runtime_seconds != null ? `${j.runtime_seconds}s` : "—"}</td>
                    <td className="mono" style={{ fontSize: 11.5 }}>{j.created_at_utc}</td>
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

