import { useRef, useState } from "react";
import { uploadDataset } from "../services/api.js";
import { formatNumber } from "./RiskBadge.jsx";

const ACCEPTED_EXTENSIONS = ".csv,.tsv,.parquet,.json,.jsonl";

export function DatasetUploadCard({
  statusInfo,
  onRefreshDatasets,
  onSelectDataset,
  onClose,
  onReviewMapping,
}) {
  const fileInputRef = useRef(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const isModal = Boolean(onClose);

  async function processFile(file) {
    if (!file || uploading) return;
    setUploading(true);
    setUploadError(null);
    setUploadResult(null);
    try {
      const uploaded = await uploadDataset(file);
      setUploadResult(uploaded);
      if (onRefreshDatasets) await onRefreshDatasets();
      if (onSelectDataset) onSelectDataset(uploaded.dataset_id);
    } catch (err) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  function handleFileChange(e) {
    const file = e.target.files?.[0];
    if (file) processFile(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) processFile(file);
  }

  function handleDragOver(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!dragActive) setDragActive(true);
  }

  function handleDragLeave(e) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  }

  const insp = uploadResult?.inspection_report;
  const suggestedCfg = insp?.suggested_mapping_config;
  const mappedCount = suggestedCfg?.column_map ? Object.keys(suggestedCfg.column_map).length : 0;
  const missingReq = insp?.missing_required_fields || [];
  const conflictCount = insp?.conflicts_requiring_confirmation
    ? Object.keys(insp.conflicts_requiring_confirmation).length
    : 0;

  return (
    <div
      className={`card${isModal ? " upload-modal-card" : ""}`}
      style={isModal ? { margin: 0, width: "min(680px, 100%)", padding: "24px 26px" } : undefined}
    >
      <div className="card-header" style={isModal ? { marginBottom: 18 } : undefined}>
        <div>
          <h3 className="card-title">Upload Dataset</h3>
          <p className="card-sub">
            CSV, TSV, Parquet, JSON, JSONL · Max{" "}
            {statusInfo ? `${Math.round(statusInfo.max_upload_bytes / (1024 * 1024))} MB` : "50 MB"}
          </p>
        </div>
        {onClose && (
          <button type="button" className="btn btn-sm" onClick={onClose} aria-label="Close upload dialog">
            Close
          </button>
        )}
      </div>

      <div
        className={`dropzone dropzone-spacious${dragActive ? " active" : ""}`}
        style={isModal ? { minHeight: 200, padding: "32px 24px" } : { minHeight: 150, padding: "24px 20px" }}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
      >
        <div className="dropzone-icon" aria-hidden="true">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
        </div>
        <div style={{ textAlign: "center" }}>
          <div style={{ fontWeight: 600, fontSize: 14.5, color: "var(--text-primary)" }}>
            {dragActive ? "Drop file to upload" : "Drag & drop your transaction file here"}
          </div>
          <div className="card-sub" style={{ marginTop: 4 }}>
            Supports CSV, TSV, Parquet, JSON, and JSONL
          </div>
        </div>
        <div>
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS}
            onChange={handleFileChange}
            style={{ display: "none" }}
          />
          <button
            type="button"
            className="btn btn-primary"
            style={{ padding: "9px 18px", fontSize: 13.5 }}
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? "Uploading..." : "Browse Files"}
          </button>
        </div>
      </div>

      {uploadError && (
        <div className="banner error" style={{ marginTop: 14 }}>
          {uploadError}
        </div>
      )}

      {uploadResult && (
        <div className="banner ok" style={{ marginTop: 14 }}>
          <div>
            Uploaded <strong>{uploadResult.original_filename}</strong> (
            {formatNumber(uploadResult.size_bytes)} bytes) as{" "}
            <span className="mono">{uploadResult.dataset_id}</span>.
          </div>
          {insp && (
            <div style={{ marginTop: 6, fontSize: 12, color: "var(--text-secondary)" }}>
              {formatNumber(insp.row_count)} rows · {formatNumber(insp.column_count)} columns ·{" "}
              {mappedCount > 0 ? `${mappedCount} suggested field(s)` : "Manual mapping needed"} ·{" "}
              Status: <span style={{ color: "#fde68a" }}>Unconfirmed</span>
              {missingReq.length > 0 ? ` · Missing: ${missingReq.join(", ")}` : ""}
              {conflictCount > 0 ? ` · ${conflictCount} conflict(s)` : ""}
            </div>
          )}
          {onReviewMapping && (
            <div style={{ marginTop: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={onReviewMapping}
              >
                Review Mapping &amp; Analyze
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
