export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");
const API_PREFIX = `${API_BASE_URL}/api/v1`;
const TOKEN_KEY = "fraudmind_session_token";

let unauthorizedHandler = null;

export function setUnauthorizedHandler(handler) {
  unauthorizedHandler = handler;
}

export function getSessionToken() {
  try {
    return window.sessionStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setSessionToken(token) {
  try {
    if (token) window.sessionStorage.setItem(TOKEN_KEY, token);
    else window.sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    // Ignore storage errors in restricted environments
  }
}

async function request(path, options = {}, { skipAuthRedirect = false } = {}) {
  const token = getSessionToken();
  const response = await fetch(`${API_PREFIX}${path}`, {
    headers: {
      Accept: "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
      ...(options.body && !(options.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : {}),
      ...options.headers,
    },
    ...options,
  });

  if (response.status === 401 && !skipAuthRedirect) {
    setSessionToken("");
    if (unauthorizedHandler) unauthorizedHandler();
  }

  if (!response.ok) {
    let message = `HTTP ${response.status} ${response.statusText}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        message = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // Ignore non-JSON error body
    }
    const err = new Error(message);
    err.status = response.status;
    throw err;
  }

  return response.json();
}

export function fetchHealth() {
  return request("/health", {}, { skipAuthRedirect: true });
}

export async function login(username, password) {
  const data = await request(
    "/auth/login",
    {
      method: "POST",
      body: JSON.stringify({ username, password }),
    },
    { skipAuthRedirect: true }
  );
  setSessionToken(data.access_token);
  return data;
}

export async function logout() {
  try {
    await request("/auth/logout", { method: "POST" }, { skipAuthRedirect: true });
  } finally {
    setSessionToken("");
  }
}

export function fetchCurrentUser() {
  return request("/auth/me", {}, { skipAuthRedirect: true });
}

export function fetchStatus() {
  return request("/status");
}

export function listDatasets() {
  return request("/datasets");
}

export function getDataset(datasetId) {
  return request(`/datasets/${encodeURIComponent(datasetId)}`);
}

export function uploadDataset(file) {
  const formData = new FormData();
  formData.append("file", file);
  return request("/datasets/upload", {
    method: "POST",
    body: formData,
  });
}

export function validateDataset(datasetId, payload) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/validate`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startDatasetAnalysis(datasetId, payload) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/analyze`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function trainDatasetModel(datasetId, payload = { mode: "auto" }) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/train`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function listJobs() {
  return request("/jobs");
}

export function getJob(jobId) {
  return request(`/jobs/${encodeURIComponent(jobId)}`);
}

export function fetchDashboardSummary(datasetId) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/dashboard/summary`);
}

export function fetchAlerts(datasetId, params = {}) {
  const qs = new URLSearchParams();
  if (params.risk_band && params.risk_band !== "all") qs.set("risk_band", params.risk_band);
  if (params.min_score !== undefined && params.min_score !== "") qs.set("min_score", String(params.min_score));
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return request(`/datasets/${encodeURIComponent(datasetId)}/alerts${suffix}`);
}

export function fetchInvestigations(datasetId, params = {}) {
  const qs = new URLSearchParams();
  if (params.risk_band && params.risk_band !== "all") qs.set("risk_band", params.risk_band);
  if (params.offset !== undefined) qs.set("offset", String(params.offset));
  if (params.limit !== undefined) qs.set("limit", String(params.limit));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return request(`/datasets/${encodeURIComponent(datasetId)}/investigations${suffix}`);
}

export function fetchSingleInvestigation(datasetId, transactionRef) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/investigations/${encodeURIComponent(transactionRef)}`
  );
}

export function fetchGraphSummary(datasetId) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/graph/summary`);
}

export function fetchGraphNetwork(datasetId, { maxNodes = 120, maxEdges = 300 } = {}) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/graph/network?max_nodes=${maxNodes}&max_edges=${maxEdges}`
  );
}

export function fetchAccountInvestigation(datasetId, accountId, maxHops = 2, maxNodes = 40) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/graph/accounts/${encodeURIComponent(accountId)}?max_hops=${maxHops}&max_nodes=${maxNodes}`
  );
}

export function fetchAssistantStatus() {
  return request("/assistant/status");
}

export function queryAssistant(datasetId, payload) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/assistant/query`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchModelMonitoring(datasetId) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/monitoring`);
}

export function fetchAccountTimeline(datasetId, accountId, limit = 100) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/accounts/${encodeURIComponent(accountId)}/timeline?limit=${limit}`
  );
}

export function listCases(datasetId) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/cases`);
}

export function createCase(datasetId, payload) {
  return request(`/datasets/${encodeURIComponent(datasetId)}/cases`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function updateCase(datasetId, caseId, payload) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/cases/${encodeURIComponent(caseId)}`,
    {
      method: "PATCH",
      body: JSON.stringify(payload),
    }
  );
}

export function addCaseNote(datasetId, caseId, text) {
  return request(
    `/datasets/${encodeURIComponent(datasetId)}/cases/${encodeURIComponent(caseId)}/notes`,
    {
      method: "POST",
      body: JSON.stringify({ text }),
    }
  );
}

async function downloadBinary(path, fallbackFilename) {
  const token = getSessionToken();
  const res = await fetch(`${API_PREFIX}${path}`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!res.ok) {
    throw new Error(`Failed to export PDF (HTTP ${res.status}).`);
  }
  const blob = await res.blob();
  const url = window.URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = fallbackFilename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.URL.revokeObjectURL(url);
}

export function downloadCasePdf(datasetId, caseId) {
  return downloadBinary(
    `/datasets/${encodeURIComponent(datasetId)}/cases/${encodeURIComponent(caseId)}/report.pdf`,
    `fintrace_${caseId}.pdf`
  );
}

export function downloadInvestigationPdf(datasetId, transactionRef) {
  return downloadBinary(
    `/datasets/${encodeURIComponent(datasetId)}/investigations/${encodeURIComponent(transactionRef)}/report.pdf`,
    `fintrace_${transactionRef}.pdf`
  );
}
