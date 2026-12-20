import { useCallback, useEffect, useState } from "react";
import {
  API_BASE_URL,
  fetchCurrentUser,
  fetchStatus,
  getSessionToken,
  listDatasets,
  logout,
  setUnauthorizedHandler,
} from "./services/api.js";
import { DatasetUploadCard } from "./components/DatasetUploadCard.jsx";
import { DashboardPage } from "./pages/DashboardPage.jsx";
import { DatasetsPage } from "./pages/DatasetsPage.jsx";
import { AlertsPage } from "./pages/AlertsPage.jsx";
import { InvestigationPage } from "./pages/InvestigationPage.jsx";
import { GraphPage } from "./pages/GraphPage.jsx";
import { AssistantPage } from "./pages/AssistantPage.jsx";
import { LoginPage } from "./pages/LoginPage.jsx";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard", icon: "M3 13h8V3H3v10zm0 8h8v-6H3v6zm10 0h8V11h-8v10zm0-18v6h8V3h-8z" },
  { id: "datasets", label: "Datasets", icon: "M4 6c0-1.66 3.58-3 8-3s8 1.34 8 3-3.58 3-8 3-8-1.34-8-3zm0 6c0 1.66 3.58 3 8 3s8-1.34 8-3m-16 6c0 1.66 3.58 3 8 3s8-1.34 8-3M4 6v12m16-12v12" },
  { id: "alerts", label: "Alerts", icon: "M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z" },
  { id: "investigation", label: "Investigations", icon: "M21 21l-4.35-4.35M11 19a8 8 0 100-16 8 8 0 000 16z" },
  { id: "graph", label: "Graph", icon: "M6 6a2 2 0 100-4 2 2 0 000 4zm12 0a2 2 0 100-4 2 2 0 000 4zm-6 16a2 2 0 100-4 2 2 0 000 4zM6 6l6 12m6-12l-6 12M8 4h8" },
  { id: "assistant", label: "Investigation Assistant", icon: "M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" },
];

const PAGE_TITLES = {
  dashboard: "Executive Dashboard",
  datasets: "Dataset Management",
  alerts: "Fraud Alerts",
  investigation: "Transaction Investigation",
  graph: "Graph Investigation",
  assistant: "Investigation Assistant",
};

function App() {
  const [authChecking, setAuthChecking] = useState(true);
  const [user, setUser] = useState(null);
  const [page, setPage] = useState("dashboard");
  const [statusInfo, setStatusInfo] = useState(null);
  const [backendOnline, setBackendOnline] = useState(null);
  const [datasets, setDatasets] = useState([]);
  const [activeDatasetId, setActiveDatasetId] = useState("");
  const [selectedTxRef, setSelectedTxRef] = useState("");
  const [selectedAccountId, setSelectedAccountId] = useState("");
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);
  const [refreshError, setRefreshError] = useState(null);

  useEffect(() => {
    if (!showUploadModal) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") setShowUploadModal(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [showUploadModal]);

  useEffect(() => {
    setUnauthorizedHandler(() => {
      setUser(null);
      setDatasets([]);
      setActiveDatasetId("");
    });
    if (!getSessionToken()) {
      setAuthChecking(false);
      return;
    }
    fetchCurrentUser()
      .then((u) => setUser(u))
      .catch(() => setUser(null))
      .finally(() => setAuthChecking(false));
  }, []);

  const refreshDatasets = useCallback(async () => {
    if (!user) return false;
    try {
      const [st, list] = await Promise.all([fetchStatus(), listDatasets()]);
      setStatusInfo(st);
      setBackendOnline(true);
      setRefreshError(null);
      setDatasets(list);
      setActiveDatasetId((curr) => {
        if (curr && list.some((d) => d.dataset_id === curr)) return curr;
        const analyzed = list.find((d) => d.has_analysis);
        return analyzed ? analyzed.dataset_id : list[0]?.dataset_id || "";
      });
      return true;
    } catch (err) {
      setBackendOnline(false);
      setRefreshError(err?.message || "Failed to refresh dataset state from backend.");
      return false;
    }
  }, [user]);

  async function handleRefreshAll() {
    if (!user || refreshing) return;
    setRefreshing(true);
    setRefreshError(null);
    try {
      const ok = await refreshDatasets();
      if (ok) {
        setRefreshTick((t) => t + 1);
      }
    } finally {
      setRefreshing(false);
    }
  }

  useEffect(() => {
    if (user) refreshDatasets();
  }, [user, refreshDatasets]);

  async function handleLogout() {
    await logout();
    setUser(null);
    setDatasets([]);
    setActiveDatasetId("");
    setSelectedTxRef("");
    setSelectedAccountId("");
  }

  function handleSelectTransaction(txRef) {
    setSelectedTxRef(txRef);
    setPage("investigation");
  }

  function handleOpenAccount(accountId) {
    setSelectedAccountId(accountId);
    setPage("graph");
  }

  function handleSelectDataset(dsId) {
    setActiveDatasetId(dsId);
    setSelectedTxRef("");
    setSelectedAccountId("");
  }

  if (authChecking) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", background: "var(--bg-app)", color: "var(--text-secondary)" }}>
        Checking session...
      </div>
    );
  }

  if (!user) {
    return <LoginPage onAuthenticated={(u) => setUser(u)} />;
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">FT</div>
          <div>
            <div className="brand-title">FinTrace</div>
            <div className="brand-sub">Fraud Intelligence</div>
          </div>
        </div>

        <nav className="nav-list" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-btn ${page === item.id ? "active" : ""}`}
              onClick={() => setPage(item.id)}
            >
              <svg
                className="nav-icon"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d={item.icon} />
              </svg>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <span className="mono" style={{ fontSize: 11.5, color: "var(--text-primary)" }}>
              {user.username} <span className="badge info">{user.role}</span>
            </span>
            <button type="button" className="btn btn-sm" onClick={handleLogout}>
              Sign out
            </button>
          </div>
          <div className="health-pill">
            <span className={`dot ${backendOnline === true ? "ok" : backendOnline === false ? "err" : ""}`} />
            <span>
              {backendOnline === true
                ? "API connected"
                : backendOnline === false
                ? "API offline"
                : "Connecting..."}
            </span>
          </div>
          <div className="privacy-tag">Local-only mode</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <h1 className="topbar-title">{PAGE_TITLES[page]}</h1>
          <div className="topbar-controls">
            <label htmlFor="active-dataset-select" className="card-sub" style={{ margin: 0 }}>
              Dataset:
            </label>
            <select
              id="active-dataset-select"
              className="select mono"
              value={activeDatasetId}
              onChange={(e) => handleSelectDataset(e.target.value)}
              style={{ minWidth: 220 }}
            >
              {datasets.length === 0 && <option value="">No datasets</option>}
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.original_filename}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn btn-sm"
              disabled={refreshing}
              onClick={handleRefreshAll}
            >
              {refreshing ? "Refreshing..." : "Refresh"}
            </button>
            {page === "dashboard" && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setShowUploadModal(true)}
              >
                + Upload Dataset
              </button>
            )}
          </div>
        </header>

        {showUploadModal && (
          <div
            className="modal-backdrop"
            role="dialog"
            aria-modal="true"
            aria-label="Upload Dataset"
            onClick={(e) => {
              if (e.target === e.currentTarget) setShowUploadModal(false);
            }}
          >
            <DatasetUploadCard
              statusInfo={statusInfo}
              onRefreshDatasets={refreshDatasets}
              onSelectDataset={handleSelectDataset}
              onClose={() => setShowUploadModal(false)}
              onReviewMapping={() => {
                setShowUploadModal(false);
                setPage("datasets");
              }}
            />
          </div>
        )}

        <main className="content">
          {backendOnline === false && (
            <div className="banner error">
              Backend API unreachable{API_BASE_URL ? <> (<span className="code-inline">{API_BASE_URL}</span>)</> : ""}. Verify the backend service is running and reachable.
            </div>
          )}

          {backendOnline !== false && refreshError && (
            <div className="banner error">{refreshError}</div>
          )}

          {page === "dashboard" && (
            <DashboardPage
              datasetId={activeDatasetId}
              refreshKey={refreshTick}
              onNavigate={setPage}
              onSelectTransaction={handleSelectTransaction}
              onOpenAccount={handleOpenAccount}
            />
          )}
          {page === "datasets" && (
            <DatasetsPage
              datasets={datasets}
              activeDatasetId={activeDatasetId}
              statusInfo={statusInfo}
              onSelectDataset={handleSelectDataset}
              onRefreshDatasets={refreshDatasets}
              onNavigate={setPage}
            />
          )}
          {page === "alerts" && (
            <AlertsPage
              datasetId={activeDatasetId}
              refreshKey={refreshTick}
              onNavigate={setPage}
              onSelectTransaction={handleSelectTransaction}
              onOpenAccount={handleOpenAccount}
            />
          )}
          {page === "investigation" && (
            <InvestigationPage
              datasetId={activeDatasetId}
              refreshKey={refreshTick}
              selectedTxRef={selectedTxRef}
              onSelectTransaction={setSelectedTxRef}
              onOpenAccount={handleOpenAccount}
              onNavigate={setPage}
            />
          )}
          {page === "graph" && (
            <GraphPage
              datasetId={activeDatasetId}
              refreshKey={refreshTick}
              selectedAccountId={selectedAccountId}
              onSelectAccount={setSelectedAccountId}
              onSelectTransaction={handleSelectTransaction}
              onNavigate={setPage}
            />
          )}
          {page === "assistant" && (
            <AssistantPage
              datasetId={activeDatasetId}
              refreshKey={refreshTick}
              initialTxRef={selectedTxRef}
              initialAccountId={selectedAccountId}
              onSelectTransaction={handleSelectTransaction}
              onOpenAccount={handleOpenAccount}
              onNavigate={setPage}
            />
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
