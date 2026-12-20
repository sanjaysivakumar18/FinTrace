import { useEffect, useMemo, useRef, useState } from "react";
import { fetchGraphNetwork } from "../../services/api.js";
import { RiskBadge, formatNumber, formatScore } from "../RiskBadge.jsx";
import { LoadingState } from "../StateViews.jsx";
import {
  colorForGroup,
  computeFitTransform,
  computeNetworkLayout,
  radiusForNode,
} from "./networkLayout.js";

const VIEW_WIDTH = 960;
const VIEW_HEIGHT = 540;

const MODES = [
  { id: "all", label: "Entire Network" },
  { id: "suspicious", label: "Suspicious Connections" },
  { id: "high_connectivity", label: "High Connectivity" },
  { id: "selected", label: "Selected Account Network" },
  { id: "groups", label: "Connected Groups" },
];

function formatMoney(val, currency) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const prefix = currency ? `${currency} ` : "";
  return `${prefix}${formatScore(val, 2)}`;
}

function nodeColor(node, isSelected) {
  if (isSelected) return { fill: "#0ea5e9", stroke: "#e0f2fe" };
  if (node.risk_band === "high") return { fill: "#dc2626", stroke: "#fecaca" };
  if (node.has_suspicious_indicator) return { fill: "#b91c1c", stroke: "#fca5a5" };
  if (node.risk_band === "elevated") return { fill: "#ea580c", stroke: "#fed7aa" };
  if (node.risk_band === "moderate") return { fill: "#d97706", stroke: "#fde68a" };
  return { fill: "#1e3a5f", stroke: "#64748b" };
}

function getEdgeKey(edge) {
  return edge.id || `${edge.origin_account_id}__${edge.destination_account_id}`;
}

export function AccountNetworkPanel({
  datasetId,
  refreshKey = 0,
  onSelectTransaction,
  onOpenAccount,
  onOpenFullGraph,
  initialAccountId = "",
  maxNodes = 120,
  maxEdges = 300,
  title = "Account Network",
}) {
  const [netState, setNetState] = useState({
    loading: Boolean(datasetId),
    error: null,
    data: null,
    loadedId: null,
  });

  // Exploration & filter controls
  const [viewMode, setViewMode] = useState("all");
  const [searchTerm, setSearchTerm] = useState("");
  const [riskFilter, setRiskFilter] = useState("all");
  const [typeFilter, setTypeFilter] = useState("all");
  const [minAmount, setMinAmount] = useState("");
  const [groupFilter, setGroupFilter] = useState("all");
  const [showNormalEdges, setShowNormalEdges] = useState(true);
  const [showSuspiciousEdges, setShowSuspiciousEdges] = useState(true);
  const [highlightHighConn, setHighlightHighConn] = useState(false);

  // Selection & UI state
  const [selectedNodeId, setSelectedNodeId] = useState(initialAccountId || null);
  const [selectedEdgeId, setSelectedEdgeId] = useState(null);
  const [isolatedAccountId, setIsolatedAccountId] = useState(null);
  const [fullscreen, setFullscreen] = useState(false);
  const [hovered, setHovered] = useState(null);
  const [posVersion, setPosVersion] = useState(0);

  // Refs for smooth 60fps zoom/pan/drag without unnecessary React rerenders
  const svgRef = useRef(null);
  const viewportRef = useRef(null);
  const transformRef = useRef({ x: 0, y: 0, k: 1 });
  const positionsRef = useRef(new Map());
  const panStateRef = useRef(null);
  const nodeDragRef = useRef(null);
  const dragRafRef = useRef(null);

  useEffect(() => {
    if (!datasetId) {
      setNetState({ loading: false, error: null, data: null, loadedId: null });
      setSelectedNodeId(null);
      setSelectedEdgeId(null);
      setIsolatedAccountId(null);
      return;
    }
    let cancelled = false;
    setNetState((prev) => ({
      loading: true,
      error: null,
      data: prev.loadedId === datasetId ? prev.data : null,
      loadedId: prev.loadedId,
    }));
    // Reset dataset-scoped selections and filters cleanly on dataset switch.
    setSelectedNodeId(initialAccountId || null);
    setSelectedEdgeId(null);
    setIsolatedAccountId(null);
    setViewMode("all");
    setSearchTerm("");
    setRiskFilter("all");
    setTypeFilter("all");
    setMinAmount("");
    setGroupFilter("all");
    setShowNormalEdges(true);
    setShowSuspiciousEdges(true);

    fetchGraphNetwork(datasetId, { maxNodes, maxEdges })
      .then((data) => {
        if (cancelled) return;
        setNetState({ loading: false, error: null, data, loadedId: datasetId });
      })
      .catch((err) => {
        if (cancelled) return;
        setNetState({
          loading: false,
          error: err?.message || "Failed to load account network.",
          data: null,
          loadedId: datasetId,
        });
      });

    return () => {
      cancelled = true;
    };
  }, [datasetId, maxNodes, maxEdges, refreshKey]);

  useEffect(() => {
    if (!fullscreen) return undefined;
    const onKey = (e) => {
      if (e.key === "Escape") setFullscreen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [fullscreen]);

  const rawData = netState.loadedId === datasetId ? netState.data : null;
  const allNodes = rawData?.nodes || [];
  const allEdges = rawData?.edges || [];
  const currency = rawData?.default_currency || null;

  const nodeMap = useMemo(() => {
    const m = new Map();
    for (const n of allNodes) m.set(n.account_id, n);
    return m;
  }, [allNodes]);

  // Apply all real-data exploration modes and filters.
  const filtered = useMemo(() => {
    if (!allNodes.length) return { nodes: [], edges: [] };

    const minAmtNum = minAmount !== "" && !Number.isNaN(Number(minAmount)) ? Number(minAmount) : 0;
    const q = searchTerm.trim().toLowerCase();

    // 1. Edge filtering
    let edges = allEdges.filter((e) => {
      if (e.is_suspicious && !showSuspiciousEdges) return false;
      if (!e.is_suspicious && !showNormalEdges) return false;
      if (minAmtNum > 0 && (Number(e.abs_total_amount) || 0) < minAmtNum) return false;
      if (typeFilter !== "all" && !(e.transaction_types || []).includes(typeFilter)) return false;
      if (groupFilter !== "all" && e.group_id !== groupFilter) return false;
      return true;
    });

    if (viewMode === "suspicious") {
      edges = edges.filter((e) => e.is_suspicious);
    }

    // 2. Node filtering
    const connectedByEdges = new Set();
    for (const e of edges) {
      connectedByEdges.add(e.origin_account_id);
      connectedByEdges.add(e.destination_account_id);
    }

    const focusId = isolatedAccountId || (viewMode === "selected" ? selectedNodeId : null);
    let focusSet = null;
    if (focusId && nodeMap.has(focusId)) {
      focusSet = new Set([focusId]);
      for (const e of edges) {
        if (e.origin_account_id === focusId) focusSet.add(e.destination_account_id);
        if (e.destination_account_id === focusId) focusSet.add(e.origin_account_id);
      }
      edges = edges.filter((e) => focusSet.has(e.origin_account_id) && focusSet.has(e.destination_account_id));
    }

    let nodes = allNodes.filter((n) => {
      if (groupFilter !== "all" && n.group_id !== groupFilter) return false;
      if (riskFilter !== "all" && n.risk_band !== riskFilter) return false;
      if (focusSet && !focusSet.has(n.account_id)) return false;
      if (viewMode === "suspicious" && !connectedByEdges.has(n.account_id) && !n.has_suspicious_indicator) return false;
      if (viewMode === "high_connectivity" && !n.is_high_connectivity) return false;
      if (typeFilter !== "all" || minAmtNum > 0) {
        if (!connectedByEdges.has(n.account_id)) return false;
      }
      if (q && !n.account_id.toLowerCase().includes(q) && !focusSet) {
        // Keep exact/substring matches plus their direct neighbors for context.
        const isNeighbor = edges.some(
          (e) =>
            (e.origin_account_id === n.account_id && e.destination_account_id.toLowerCase().includes(q)) ||
            (e.destination_account_id === n.account_id && e.origin_account_id.toLowerCase().includes(q))
        );
        if (!isNeighbor) return false;
      }
      return true;
    });

    const nodeIdSet = new Set(nodes.map((n) => n.account_id));
    edges = edges.filter((e) => nodeIdSet.has(e.origin_account_id) && nodeIdSet.has(e.destination_account_id));
    return { nodes, edges };
  }, [
    allNodes,
    allEdges,
    nodeMap,
    viewMode,
    searchTerm,
    riskFilter,
    typeFilter,
    minAmount,
    groupFilter,
    showNormalEdges,
    showSuspiciousEdges,
    isolatedAccountId,
    selectedNodeId,
  ]);

  const maxVolume = useMemo(
    () => Math.max(1, ...filtered.nodes.map((n) => Number(n.total_volume) || 0)),
    [filtered.nodes]
  );

  // Compute reproducible layout when the base dataset graph or cluster mode changes.
  const baseLayout = useMemo(() => {
    const computed = computeNetworkLayout(allNodes, allEdges, {
      width: VIEW_WIDTH,
      height: VIEW_HEIGHT,
      groupByCluster: viewMode === "groups",
    });
    return computed;
  }, [allNodes, allEdges, viewMode === "groups"]);

  function applyDomTransform(t = transformRef.current) {
    if (viewportRef.current) {
      viewportRef.current.setAttribute("transform", `translate(${t.x}, ${t.y}) scale(${t.k})`);
    }
  }

  function fitToVisible(ids = null) {
    const targetIds = ids || filtered.nodes.map((n) => n.account_id);
    const next = computeFitTransform(positionsRef.current, targetIds, VIEW_WIDTH, VIEW_HEIGHT, 52);
    transformRef.current = next;
    applyDomTransform(next);
  }

  function resetLayout() {
    positionsRef.current = new Map(
      Array.from(baseLayout.positions.entries()).map(([id, pt]) => [id, { ...pt }])
    );
    setPosVersion((v) => v + 1);
    setTimeout(() => fitToVisible(), 0);
  }

  useEffect(() => {
    positionsRef.current = new Map(
      Array.from(baseLayout.positions.entries()).map(([id, pt]) => [id, { ...pt }])
    );
    setPosVersion((v) => v + 1);
    const ids = filtered.nodes.map((n) => n.account_id);
    const next = computeFitTransform(positionsRef.current, ids, VIEW_WIDTH, VIEW_HEIGHT, 52);
    transformRef.current = next;
    applyDomTransform(next);
  }, [baseLayout]);

  // Refit cleanly when fullscreen toggles.
  useEffect(() => {
    applyDomTransform();
  }, [fullscreen, posVersion]);

  // Compute direct neighbors & edge directions for the selected node.
  const selectionInfo = useMemo(() => {
    if (!selectedNodeId) return { neighbors: new Set(), inEdges: new Set(), outEdges: new Set() };
    const neighbors = new Set([selectedNodeId]);
    const inEdges = new Set();
    const outEdges = new Set();
    for (const e of filtered.edges) {
      const key = getEdgeKey(e);
      if (e.origin_account_id === selectedNodeId) {
        outEdges.add(key);
        neighbors.add(e.destination_account_id);
      }
      if (e.destination_account_id === selectedNodeId) {
        inEdges.add(key);
        neighbors.add(e.origin_account_id);
      }
    }
    return { neighbors, inEdges, outEdges };
  }, [selectedNodeId, filtered.edges]);

  const selectedNode = selectedNodeId ? nodeMap.get(selectedNodeId) || null : null;
  const selectedEdge = useMemo(
    () => (selectedEdgeId ? allEdges.find((e) => getEdgeKey(e) === selectedEdgeId) || null : null),
    [selectedEdgeId, allEdges]
  );

  // Compute live cluster circles from current node positions (updates after drag).
  const activeClusters = useMemo(() => {
    if (viewMode !== "groups" && (rawData?.groups?.length || 0) <= 1) return [];
    const byGroup = new Map();
    for (const n of filtered.nodes) {
      const gid = n.group_id || "group_001";
      if (!byGroup.has(gid)) byGroup.set(gid, []);
      byGroup.get(gid).push(n);
    }
    const list = [];
    let idx = 0;
    for (const [gid, members] of byGroup.entries()) {
      if (members.length < 2) continue;
      let sx = 0;
      let sy = 0;
      let count = 0;
      for (const m of members) {
        const p = positionsRef.current.get(m.account_id);
        if (!p) continue;
        sx += p.x;
        sy += p.y;
        count += 1;
      }
      if (count < 2) continue;
      const gx = sx / count;
      const gy = sy / count;
      let maxR = 28;
      for (const m of members) {
        const p = positionsRef.current.get(m.account_id);
        if (!p) continue;
        const d = Math.hypot(p.x - gx, p.y - gy) + 22;
        if (d > maxR) maxR = d;
      }
      list.push({ group_id: gid, x: gx, y: gy, r: maxR, count, color: colorForGroup(gid, idx) });
      idx += 1;
    }
    return list;
  }, [filtered.nodes, viewMode, rawData?.groups, posVersion]);

  function clientToSvg(clientX, clientY) {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    if (!rect.width || !rect.height) return { x: 0, y: 0 };
    return {
      x: ((clientX - rect.left) / rect.width) * VIEW_WIDTH,
      y: ((clientY - rect.top) / rect.height) * VIEW_HEIGHT,
    };
  }

  function handleWheel(e) {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.16 : 1 / 1.16;
    const pt = clientToSvg(e.clientX, e.clientY);
    const prev = transformRef.current;
    const nextK = Math.max(0.22, Math.min(4.0, prev.k * factor));
    const next = {
      k: nextK,
      x: pt.x - ((pt.x - prev.x) * nextK) / prev.k,
      y: pt.y - ((pt.y - prev.y) * nextK) / prev.k,
    };
    transformRef.current = next;
    applyDomTransform(next);
  }

  function zoomBy(factor) {
    const prev = transformRef.current;
    const nextK = Math.max(0.22, Math.min(4.0, prev.k * factor));
    const cx = VIEW_WIDTH / 2;
    const cy = VIEW_HEIGHT / 2;
    const next = {
      k: nextK,
      x: cx - ((cx - prev.x) * nextK) / prev.k,
      y: cy - ((cy - prev.y) * nextK) / prev.k,
    };
    transformRef.current = next;
    applyDomTransform(next);
  }

  function focusNode(accountId, zoomScale = 1.9) {
    const p = positionsRef.current.get(accountId);
    if (!p) return;
    const k = Math.max(transformRef.current.k, zoomScale);
    const next = {
      k,
      x: VIEW_WIDTH / 2 - p.x * k,
      y: VIEW_HEIGHT / 2 - p.y * k,
    };
    transformRef.current = next;
    applyDomTransform(next);
  }

  function handleCanvasPointerDown(e) {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    const pt = clientToSvg(e.clientX, e.clientY);
    panStateRef.current = {
      startX: pt.x,
      startY: pt.y,
      originX: transformRef.current.x,
      originY: transformRef.current.y,
      moved: false,
    };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  }

  function handleCanvasPointerMove(e) {
    const pt = clientToSvg(e.clientX, e.clientY);
    if (nodeDragRef.current) {
      const drag = nodeDragRef.current;
      const t = transformRef.current;
      const worldX = (pt.x - t.x) / t.k;
      const worldY = (pt.y - t.y) / t.k;
      if (Math.hypot(pt.x - drag.startPtX, pt.y - drag.startPtY) > 3) {
        drag.moved = true;
      }
      positionsRef.current.set(drag.accountId, { x: worldX, y: worldY });
      if (!dragRafRef.current) {
        dragRafRef.current = requestAnimationFrame(() => {
          dragRafRef.current = null;
          setPosVersion((v) => v + 1);
        });
      }
      return;
    }
    if (panStateRef.current) {
      const pan = panStateRef.current;
      const dx = pt.x - pan.startX;
      const dy = pt.y - pan.startY;
      if (Math.hypot(dx, dy) > 3) pan.moved = true;
      const next = { ...transformRef.current, x: pan.originX + dx, y: pan.originY + dy };
      transformRef.current = next;
      applyDomTransform(next);
    }
  }

  function handleCanvasPointerUp(e) {
    if (nodeDragRef.current) {
      const drag = nodeDragRef.current;
      nodeDragRef.current = null;
      if (!drag.moved) {
        setSelectedNodeId(drag.accountId);
        setSelectedEdgeId(null);
      }
      return;
    }
    if (panStateRef.current) {
      const pan = panStateRef.current;
      panStateRef.current = null;
      if (!pan.moved && e.target === svgRef.current) {
        setSelectedNodeId(null);
        setSelectedEdgeId(null);
      }
    }
  }

  function handleNodePointerDown(e, accountId) {
    e.stopPropagation();
    const pt = clientToSvg(e.clientX, e.clientY);
    nodeDragRef.current = {
      accountId,
      startPtX: pt.x,
      startPtY: pt.y,
      moved: false,
    };
    svgRef.current?.setPointerCapture?.(e.pointerId);
  }

  function clearFilters() {
    setViewMode("all");
    setSearchTerm("");
    setRiskFilter("all");
    setTypeFilter("all");
    setMinAmount("");
    setGroupFilter("all");
    setShowNormalEdges(true);
    setShowSuspiciousEdges(true);
    setHighlightHighConn(false);
    setIsolatedAccountId(null);
    setTimeout(() => fitToVisible(allNodes.map((n) => n.account_id)), 0);
  }

  function handleSearchSubmit(e) {
    e.preventDefault();
    const q = searchTerm.trim().toLowerCase();
    if (!q) return;
    const match = allNodes.find((n) => n.account_id.toLowerCase() === q) ||
      allNodes.find((n) => n.account_id.toLowerCase().includes(q));
    if (match) {
      setSelectedNodeId(match.account_id);
      setSelectedEdgeId(null);
      focusNode(match.account_id, 1.8);
    }
  }

  function jumpToAccount(accountId) {
    if (!accountId) return;
    setSelectedNodeId(accountId);
    setSelectedEdgeId(null);
    focusNode(accountId, 1.7);
  }

  // Render states
  if (!datasetId) return null;

  if (netState.loading && !rawData) {
    return (
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">{title}</h3>
        </div>
        <LoadingState message="Loading account network..." />
      </div>
    );
  }

  if (netState.error) {
    return (
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">{title}</h3>
        </div>
        <div className="banner error">{netState.error}</div>
      </div>
    );
  }

  if (!rawData?.graph_available) {
    return (
      <div className="card">
        <div className="card-header">
          <h3 className="card-title">{title}</h3>
          {onOpenFullGraph && (
            <button type="button" className="btn btn-sm" onClick={onOpenFullGraph}>
              Open Graph Investigation
            </button>
          )}
        </div>
        <div className="banner warn">
          {rawData?.reason || "Graph analysis is unavailable for this dataset."}
        </div>
      </div>
    );
  }

  const hasSelection = Boolean(selectedNodeId || selectedEdgeId);

  return (
    <div className={`card network-card${fullscreen ? " fullscreen" : ""}`}>
      <div className="card-header">
        <div>
          <h3 className="card-title">{title}</h3>
          <p className="card-sub">
            {formatNumber(filtered.nodes.length)} of {formatNumber(rawData.total_accounts_full)} accounts ·{" "}
            {formatNumber(filtered.edges.length)} of {formatNumber(rawData.total_edges_full)} relationships
            {rawData.truncated ? " (prioritized subset)" : ""}
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setFullscreen((f) => !f)}
          >
            {fullscreen ? "Exit Fullscreen" : "Fullscreen"}
          </button>
          {onOpenFullGraph && (
            <button type="button" className="btn btn-sm" onClick={onOpenFullGraph}>
              Open Graph Investigation
            </button>
          )}
        </div>
      </div>

      <div className="network-tabs">
        {MODES.map((m) => (
          <button
            key={m.id}
            type="button"
            className={`network-tab${viewMode === m.id ? " active" : ""}`}
            onClick={() => {
              setViewMode(m.id);
              if (m.id !== "selected") setIsolatedAccountId(null);
            }}
          >
            {m.label}
          </button>
        ))}
        {isolatedAccountId && (
          <span className="badge info" style={{ alignSelf: "center" }}>
            Isolated: {isolatedAccountId}
            <button
              type="button"
              style={{ marginLeft: 6, background: "none", border: "none", color: "inherit", cursor: "pointer", padding: 0 }}
              onClick={() => setIsolatedAccountId(null)}
            >
              ×
            </button>
          </span>
        )}
      </div>

      <form className="network-toolbar" onSubmit={handleSearchSubmit}>
        <input
          className="input mono"
          style={{ width: 175 }}
          placeholder="Search account ID..."
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
        />
        <select className="select" value={riskFilter} onChange={(e) => setRiskFilter(e.target.value)} aria-label="Risk level filter">
          <option value="all">Risk: All</option>
          <option value="high">High</option>
          <option value="elevated">Elevated</option>
          <option value="moderate">Moderate</option>
          <option value="low">Low</option>
          <option value="unscored">Unscored</option>
        </select>
        <select className="select" value={typeFilter} onChange={(e) => setTypeFilter(e.target.value)} aria-label="Transaction type filter">
          <option value="all">Type: All</option>
          {(rawData.available_transaction_types || []).map((t) => (
            <option key={t} value={t}>{t}</option>
          ))}
        </select>
        <input
          className="input mono"
          style={{ width: 115 }}
          type="number"
          min="0"
          step="any"
          placeholder="Min amount"
          value={minAmount}
          onChange={(e) => setMinAmount(e.target.value)}
        />
        {(rawData.groups?.length || 0) > 1 && (
          <select className="select" value={groupFilter} onChange={(e) => setGroupFilter(e.target.value)} aria-label="Connected group filter">
            <option value="all">Group: All</option>
            {rawData.groups.slice(0, 30).map((g) => (
              <option key={g.group_id} value={g.group_id}>
                {g.group_id} ({g.node_count})
              </option>
            ))}
          </select>
        )}
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11.5, color: "var(--text-secondary)", cursor: "pointer" }}>
          <input type="checkbox" checked={showNormalEdges} onChange={(e) => setShowNormalEdges(e.target.checked)} />
          Normal
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11.5, color: "var(--text-secondary)", cursor: "pointer" }}>
          <input type="checkbox" checked={showSuspiciousEdges} onChange={(e) => setShowSuspiciousEdges(e.target.checked)} />
          Suspicious
        </label>
        <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11.5, color: "var(--text-secondary)", cursor: "pointer" }}>
          <input type="checkbox" checked={highlightHighConn} onChange={(e) => setHighlightHighConn(e.target.checked)} />
          High Connectivity
        </label>
        <button type="button" className="btn btn-sm" onClick={clearFilters}>
          Clear Filters
        </button>
      </form>

      <div className="network-layout">
        <div className="network-stage">
          <div className="network-controls-overlay">
            <button type="button" className="network-ctrl-btn" onClick={() => zoomBy(1.25)} title="Zoom in">+</button>
            <button type="button" className="network-ctrl-btn" onClick={() => zoomBy(1 / 1.25)} title="Zoom out">−</button>
            <button type="button" className="network-ctrl-btn" onClick={() => fitToVisible()} title="Fit to screen">Fit</button>
            <button type="button" className="network-ctrl-btn" onClick={resetLayout} title="Reset layout">Reset</button>
          </div>

          {filtered.nodes.length === 0 ? (
            <div style={{ padding: 48, textAlign: "center", color: "var(--text-secondary)" }}>
              No accounts match the active filters.{" "}
              <button type="button" className="btn-link" onClick={clearFilters}>
                Clear filters
              </button>
            </div>
          ) : (
            <svg
              ref={svgRef}
              viewBox={`0 0 ${VIEW_WIDTH} ${VIEW_HEIGHT}`}
              style={{ width: "100%", height: fullscreen ? "100%" : 500, display: "block", cursor: "grab" }}
              onWheel={handleWheel}
              onPointerDown={handleCanvasPointerDown}
              onPointerMove={handleCanvasPointerMove}
              onPointerUp={handleCanvasPointerUp}
              onPointerLeave={() => {
                setHovered(null);
              }}
            >
              <defs>
                <marker id="net-arrow-neutral" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
                </marker>
                <marker id="net-arrow-in" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
                </marker>
                <marker id="net-arrow-out" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa" />
                </marker>
                <marker id="net-arrow-susp" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#ef4444" />
                </marker>
                <marker id="net-arrow-sel" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="7" markerHeight="7" orient="auto">
                  <path d="M 0 1 L 10 5 L 0 9 z" fill="#e0f2fe" />
                </marker>
              </defs>

              <g ref={viewportRef}>
                {/* Cluster boundary halos */}
                {activeClusters.map((c) => (
                  <g key={c.group_id}>
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={c.r}
                      fill={c.color}
                      fillOpacity={viewMode === "groups" ? 0.08 : 0.03}
                      stroke={c.color}
                      strokeOpacity={viewMode === "groups" ? 0.45 : 0.18}
                      strokeWidth={1.2}
                      strokeDasharray="6 4"
                    />
                    {viewMode === "groups" && (
                      <text
                        x={c.x}
                        y={c.y - c.r + 14}
                        textAnchor="middle"
                        fontSize="10"
                        fill={c.color}
                        fontFamily="var(--font-mono)"
                      >
                        {c.group_id} ({c.count})
                      </text>
                    )}
                  </g>
                ))}

                {/* Directed transaction edges */}
                {filtered.edges.map((e) => {
                  const key = getEdgeKey(e);
                  const a = positionsRef.current.get(e.origin_account_id);
                  const b = positionsRef.current.get(e.destination_account_id);
                  if (!a || !b) return null;

                  const isEdgeSel = selectedEdgeId === key;
                  const isIn = selectionInfo.inEdges.has(key);
                  const isOut = selectionInfo.outEdges.has(key);
                  const dim = hasSelection && !isEdgeSel && !isIn && !isOut;

                  let stroke = e.is_suspicious ? "#ef4444" : "#475569";
                  let marker = e.is_suspicious ? "url(#net-arrow-susp)" : "url(#net-arrow-neutral)";
                  if (isIn) {
                    stroke = "#38bdf8";
                    marker = "url(#net-arrow-in)";
                  } else if (isOut) {
                    stroke = "#a78bfa";
                    marker = "url(#net-arrow-out)";
                  }
                  if (isEdgeSel) {
                    stroke = "#e0f2fe";
                    marker = "url(#net-arrow-sel)";
                  }

                  const targetNode = nodeMap.get(e.destination_account_id);
                  const targetR = targetNode ? radiusForNode(targetNode, maxVolume) + 2 : 10;
                  const dx = b.x - a.x;
                  const dy = b.y - a.y;
                  const dist = Math.hypot(dx, dy) || 1;
                  const x2 = b.x - (dx / dist) * targetR;
                  const y2 = b.y - (dy / dist) * targetR;
                  const sw = isEdgeSel ? 3.2 : Math.min(3.5, 1.1 + Math.log10((e.tx_count || 1) + 1) * 1.4);

                  return (
                    <g key={key} opacity={dim ? 0.14 : isEdgeSel || isIn || isOut ? 1 : e.is_suspicious ? 0.85 : 0.48}>
                      <line
                        x1={a.x}
                        y1={a.y}
                        x2={x2}
                        y2={y2}
                        stroke="transparent"
                        strokeWidth={11}
                        style={{ cursor: "pointer" }}
                        onClick={(ev) => {
                          ev.stopPropagation();
                          setSelectedEdgeId(key);
                          setSelectedNodeId(null);
                        }}
                      />
                      <line
                        x1={a.x}
                        y1={a.y}
                        x2={x2}
                        y2={y2}
                        stroke={stroke}
                        strokeWidth={sw}
                        markerEnd={marker}
                        pointerEvents="none"
                      />
                    </g>
                  );
                })}

                {/* Account nodes */}
                {filtered.nodes.map((n) => {
                  const p = positionsRef.current.get(n.account_id);
                  if (!p) return null;
                  const isSel = selectedNodeId === n.account_id;
                  const isNeighbor = selectionInfo.neighbors.has(n.account_id);
                  const isEdgeEnd =
                    selectedEdge &&
                    (selectedEdge.origin_account_id === n.account_id ||
                      selectedEdge.destination_account_id === n.account_id);
                  const dim =
                    (selectedNodeId && !isNeighbor) ||
                    (selectedEdgeId && !isEdgeEnd);
                  const r = radiusForNode(n, maxVolume);
                  const { fill, stroke } = nodeColor(n, isSel);
                  const showLabel =
                    isSel ||
                    isEdgeEnd ||
                    (selectedNodeId && isNeighbor) ||
                    n.has_suspicious_indicator ||
                    n.risk_band === "elevated" ||
                    n.risk_band === "high" ||
                    filtered.nodes.length <= 32 ||
                    (highlightHighConn && n.is_high_connectivity);

                  return (
                    <g
                      key={n.account_id}
                      transform={`translate(${p.x}, ${p.y})`}
                      opacity={dim ? 0.22 : 1}
                      style={{ cursor: "pointer" }}
                      onPointerDown={(ev) => handleNodePointerDown(ev, n.account_id)}
                      onDoubleClick={(ev) => {
                        ev.stopPropagation();
                        setSelectedNodeId(n.account_id);
                        setSelectedEdgeId(null);
                        focusNode(n.account_id, 2.0);
                      }}
                      onPointerEnter={(ev) => {
                        const rect = svgRef.current?.getBoundingClientRect();
                        setHovered({
                          node: n,
                          x: rect ? ev.clientX - rect.left + 12 : 16,
                          y: rect ? ev.clientY - rect.top + 12 : 16,
                        });
                      }}
                      onPointerMove={(ev) => {
                        const rect = svgRef.current?.getBoundingClientRect();
                        if (rect) {
                          setHovered((h) =>
                            h ? { ...h, x: ev.clientX - rect.left + 12, y: ev.clientY - rect.top + 12 } : h
                          );
                        }
                      }}
                      onPointerLeave={() => setHovered(null)}
                    >
                      {(isSel || (highlightHighConn && n.is_high_connectivity)) && (
                        <circle
                          r={r + 5}
                          fill="none"
                          stroke={isSel ? "#38bdf8" : "#fcd34d"}
                          strokeWidth={1.8}
                          strokeOpacity={0.75}
                          strokeDasharray={isSel ? undefined : "3 2"}
                        />
                      )}
                      <circle r={r} fill={fill} stroke={stroke} strokeWidth={isSel ? 2.4 : 1.4} />
                      {showLabel && (
                        <text
                          y={r + 12}
                          textAnchor="middle"
                          fontSize="9.5"
                          fontFamily="var(--font-mono)"
                          fill={isSel ? "#e0f2fe" : "#cbd5e1"}
                          pointerEvents="none"
                        >
                          {n.account_id}
                        </text>
                      )}
                    </g>
                  );
                })}
              </g>
            </svg>
          )}

          {hovered?.node && (
            <div
              className="network-tooltip"
              style={{
                left: Math.min(hovered.x, 620),
                top: Math.max(8, Math.min(hovered.y, 380)),
              }}
            >
              <div className="mono" style={{ fontWeight: 600, marginBottom: 4 }}>{hovered.node.account_id}</div>
              <div>Risk: <RiskBadge band={hovered.node.risk_band} /> {hovered.node.risk_score != null ? `(${formatScore(hovered.node.risk_score, 2)})` : ""}</div>
              <div>Connections: <span className="mono">{hovered.node.total_degree}</span></div>
              <div>Transactions: <span className="mono">{hovered.node.total_tx_count}</span></div>
              <div>Volume: <span className="mono">{formatMoney(hovered.node.total_volume, currency)}</span></div>
              {hovered.node.indicator_count > 0 && (
                <div style={{ color: "#fca5a5", marginTop: 3 }}>
                  {hovered.node.indicator_count} indicator{hovered.node.indicator_count === 1 ? "" : "s"}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Dynamic Account / Edge Details Panel */}
        <aside className="network-sidepanel">
          {selectedNode ? (
            <>
              <div className="evidence-head">
                <div>
                  <div className="kv-label">Account</div>
                  <div className="mono" style={{ fontWeight: 600, fontSize: 13.5 }}>{selectedNode.account_id}</div>
                </div>
                <RiskBadge band={selectedNode.risk_band} />
              </div>

              <div className="kv-grid" style={{ gridTemplateColumns: "1fr 1fr", gap: 7 }}>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">Risk Score</div>
                  <div className="kv-val mono" style={{ fontSize: 13 }}>
                    {selectedNode.risk_score != null ? `${formatScore(selectedNode.risk_score, 2)} / 100` : "Unscored"}
                  </div>
                </div>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">Connections</div>
                  <div className="kv-val mono" style={{ fontSize: 13 }}>
                    {formatNumber(selectedNode.total_degree)}
                  </div>
                </div>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">In Tx / Amt</div>
                  <div className="mono" style={{ fontSize: 11.5, marginTop: 2 }}>
                    {formatNumber(selectedNode.in_tx_count)} · {formatMoney(selectedNode.incoming_total_amount, currency)}
                  </div>
                </div>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">Out Tx / Amt</div>
                  <div className="mono" style={{ fontSize: 11.5, marginTop: 2 }}>
                    {formatNumber(selectedNode.out_tx_count)} · {formatMoney(selectedNode.outgoing_total_amount, currency)}
                  </div>
                </div>
              </div>

              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    if (isolatedAccountId === selectedNode.account_id) {
                      setIsolatedAccountId(null);
                    } else {
                      setIsolatedAccountId(selectedNode.account_id);
                      setViewMode("selected");
                      setTimeout(() => fitToVisible(), 0);
                    }
                  }}
                >
                  {isolatedAccountId === selectedNode.account_id ? "Show Full" : "Isolate Network"}
                </button>
                {onOpenAccount && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => onOpenAccount(selectedNode.account_id)}
                  >
                    Full Account View
                  </button>
                )}
              </div>

              {selectedNode.indicators?.length > 0 && (
                <div>
                  <div className="kv-label" style={{ marginBottom: 5 }}>
                    Indicators ({selectedNode.indicators.length})
                  </div>
                  <div className="stack" style={{ gap: 6 }}>
                    {selectedNode.indicators.map((ind, idx) => (
                      <div key={idx} className="evidence-item" style={{ padding: "8px 10px" }}>
                        <div className="evidence-head">
                          <span className="badge elevated">{ind.indicator_name}</span>
                          <span className="mono" style={{ fontSize: 11 }}>{formatScore(ind.indicator_score, 3)}</span>
                        </div>
                        <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>{ind.explanation}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <div className="kv-label" style={{ marginBottom: 5 }}>
                  Connected Accounts ({selectedNode.connected_accounts?.length || 0})
                </div>
                <div className="chips">
                  {(selectedNode.connected_accounts || []).slice(0, 14).map((cid) => (
                    <button key={cid} type="button" className="chip" onClick={() => jumpToAccount(cid)}>
                      {cid}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="kv-label" style={{ marginBottom: 5 }}>Recent Transactions</div>
                {(selectedNode.recent_transactions || []).length === 0 ? (
                  <p className="card-sub">No transaction details available.</p>
                ) : (
                  <div className="network-mini-list">
                    {selectedNode.recent_transactions.map((tx) => (
                      <div
                        key={tx.transaction_ref}
                        className="network-mini-item"
                        onClick={() => onSelectTransaction && tx.investigated && onSelectTransaction(tx.transaction_ref)}
                        style={{ cursor: tx.investigated && onSelectTransaction ? "pointer" : "default" }}
                      >
                        <div className="evidence-head">
                          <span className="mono" style={{ color: tx.investigated ? "#7dd3fc" : "var(--text-primary)", fontWeight: 500 }}>
                            {tx.transaction_ref}
                          </span>
                          <span className="mono">{formatMoney(tx.amount, tx.currency || currency)}</span>
                        </div>
                        <div style={{ color: "var(--text-muted)", fontSize: 10.5, display: "flex", justifyContent: "space-between", gap: 6 }}>
                          <span>
                            {tx.origin_account_id} → {tx.destination_account_id}
                            {tx.transaction_type ? ` · ${tx.transaction_type}` : ""}
                            {tx.ml_predicted_flag === 1
                              ? tx.ml_mode === "unsupervised"
                                ? " · Anomaly"
                                : " · Predicted Fraud"
                              : tx.indicator_linked
                              ? " · Graph Risk Flagged"
                              : ""}
                          </span>
                          {tx.investigated && <span style={{ color: "#7dd3fc" }}>Investigated</span>}
                        </div>
                        {tx.timestamp && (
                          <div className="mono" style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
                            {tx.timestamp}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          ) : selectedEdge ? (
            <>
              <div className="evidence-head">
                <div className="kv-label">Relationship</div>
                <RiskBadge band={selectedEdge.risk_band} />
              </div>
              <div className="mono" style={{ fontSize: 12.5, display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
                <button type="button" className="btn-link mono" onClick={() => jumpToAccount(selectedEdge.origin_account_id)}>
                  {selectedEdge.origin_account_id}
                </button>
                <span>→</span>
                <button type="button" className="btn-link mono" onClick={() => jumpToAccount(selectedEdge.destination_account_id)}>
                  {selectedEdge.destination_account_id}
                </button>
              </div>
              <div className="kv-grid" style={{ gridTemplateColumns: "1fr 1fr", gap: 7 }}>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">Tx Count</div>
                  <div className="kv-val mono" style={{ fontSize: 13 }}>{formatNumber(selectedEdge.tx_count)}</div>
                </div>
                <div className="kv-item" style={{ padding: "7px 9px" }}>
                  <div className="kv-label">Total Amount</div>
                  <div className="kv-val mono" style={{ fontSize: 12.5 }}>{formatMoney(selectedEdge.abs_total_amount, currency)}</div>
                </div>
              </div>
              {selectedEdge.transaction_types?.length > 0 && (
                <div className="chips">
                  {selectedEdge.transaction_types.map((t) => (
                    <span key={t} className="badge neutral">{t}</span>
                  ))}
                </div>
              )}
              {(selectedEdge.min_time || selectedEdge.max_time) && (
                <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                  {selectedEdge.min_time || "—"}
                  {selectedEdge.max_time && selectedEdge.max_time !== selectedEdge.min_time ? ` → ${selectedEdge.max_time}` : ""}
                </div>
              )}
              <div>
                <div className="kv-label" style={{ marginBottom: 5 }}>Transactions</div>
                <div className="network-mini-list" style={{ maxHeight: 280 }}>
                  {(selectedEdge.sample_transactions || []).map((tx) => (
                    <div
                      key={tx.transaction_ref}
                      className="network-mini-item"
                      onClick={() => onSelectTransaction && tx.investigated && onSelectTransaction(tx.transaction_ref)}
                      style={{ cursor: tx.investigated && onSelectTransaction ? "pointer" : "default" }}
                    >
                      <div className="evidence-head">
                        <span className="mono" style={{ color: tx.investigated ? "#7dd3fc" : "var(--text-primary)", fontWeight: 500 }}>
                          {tx.transaction_ref}
                        </span>
                        <span className="mono">{formatMoney(tx.amount, tx.currency || currency)}</span>
                      </div>
                      <div style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
                        {tx.transaction_type || "—"} {tx.risk_score != null ? `· Risk ${formatScore(tx.risk_score, 2)}` : ""}
                      </div>
                      {tx.timestamp && (
                        <div className="mono" style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
                          {tx.timestamp}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div style={{ color: "var(--text-secondary)", fontSize: 12.5, display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="kv-label">Details</div>
              <p style={{ margin: 0 }}>Click an account node or transaction edge to inspect money movement, indicators, and evidence.</p>
              <p className="card-sub" style={{ margin: 0 }}>Double-click any account to zoom and focus. Drag nodes to rearrange.</p>
            </div>
          )}
        </aside>
      </div>

      <div className="graph-legend">
        <span><i className="legend-dot" style={{ background: "#1e3a5f", border: "1px solid #64748b" }} />Normal</span>
        <span><i className="legend-dot" style={{ background: "#ea580c" }} />Elevated</span>
        <span><i className="legend-dot" style={{ background: "#dc2626" }} />Suspicious / High</span>
        <span><i className="legend-dot" style={{ background: "#0ea5e9" }} />Selected</span>
        <span><i className="legend-line" style={{ background: "#38bdf8" }} />Incoming</span>
        <span><i className="legend-line" style={{ background: "#a78bfa" }} />Outgoing</span>
        <span><i className="legend-line" style={{ background: "#ef4444" }} />Suspicious Edge</span>
        <span style={{ color: "var(--text-muted)", marginLeft: "auto" }}>
          Connections alone do not indicate fraud.
        </span>
      </div>
    </div>
  );
}

