/**
 * Deterministic, cluster-aware force-directed layout for FraudMind Account Network.
 * Zero randomness so reset/reload always produces the same reproducible positions.
 */

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) / 4294967295;
}

export const CLUSTER_PALETTE = [
  "#38bdf8",
  "#a78bfa",
  "#34d399",
  "#f59e0b",
  "#f472b6",
  "#60a5fa",
  "#2dd4bf",
  "#fb923c",
];

export function colorForGroup(groupId, index = 0) {
  if (!groupId) return CLUSTER_PALETTE[index % CLUSTER_PALETTE.length];
  const m = /(\d+)$/.exec(String(groupId));
  const idx = m ? Math.max(0, Number(m[1]) - 1) : Math.floor(hashString(String(groupId)) * CLUSTER_PALETTE.length);
  return CLUSTER_PALETTE[idx % CLUSTER_PALETTE.length];
}

export function radiusForNode(node, maxVolume) {
  const deg = Number(node.total_degree) || 0;
  const vol = Number(node.total_volume) || 0;
  const degPart = Math.min(8, Math.log2(deg + 1) * 2.1);
  const volPart = maxVolume > 0 ? Math.sqrt(Math.max(0, vol) / maxVolume) * 8 : 0;
  const boost = node.has_suspicious_indicator ? 2.5 : node.risk_band === "elevated" || node.risk_band === "high" ? 1.8 : 0;
  return Math.max(7.5, Math.min(20, 7 + degPart * 0.55 + volPart * 0.65 + boost));
}

export function computeNetworkLayout(nodes, edges, { width = 960, height = 540, groupByCluster = false } = {}) {
  const positions = new Map();
  if (!nodes || nodes.length === 0) {
    return { positions, clusters: [] };
  }

  const cx = width / 2;
  const cy = height / 2;

  // Group nodes by connected component so clusters arrange cleanly.
  const groupBuckets = new Map();
  for (const n of nodes) {
    const gid = n.group_id || "group_001";
    if (!groupBuckets.has(gid)) groupBuckets.set(gid, []);
    groupBuckets.get(gid).push(n);
  }
  const sortedGroups = Array.from(groupBuckets.entries()).sort((a, b) => b[1].length - a[1].length);

  // Assign deterministic initial positions in cluster rings (or one large ring for a single group).
  const groupCenters = new Map();
  if (sortedGroups.length === 1) {
    const [gid, members] = sortedGroups[0];
    groupCenters.set(gid, { x: cx, y: cy });
    const sorted = [...members].sort((a, b) => {
      const pA = (a.has_suspicious_indicator ? 2 : 0) + (a.risk_band === "high" || a.risk_band === "elevated" ? 1 : 0);
      const pB = (b.has_suspicious_indicator ? 2 : 0) + (b.risk_band === "high" || b.risk_band === "elevated" ? 1 : 0);
      return pB - pA || (b.total_degree || 0) - (a.total_degree || 0) || a.account_id.localeCompare(b.account_id);
    });
    const innerR = Math.min(width, height) * 0.16;
    const outerR = Math.min(width, height) * 0.42;
    sorted.forEach((n, idx) => {
      if (idx === 0) {
        positions.set(n.account_id, { x: cx, y: cy });
      } else {
        const ring = idx < 12 ? innerR : outerR * (0.68 + 0.32 * ((idx % 3) / 2));
        const angle = ((2 * Math.PI) / Math.max(1, sorted.length - 1)) * (idx - 1) + hashString(n.account_id) * 0.25;
        positions.set(n.account_id, {
          x: cx + ring * 1.32 * Math.cos(angle),
          y: cy + ring * 0.88 * Math.sin(angle),
        });
      }
    });
  } else {
    const cols = Math.max(1, Math.ceil(Math.sqrt(sortedGroups.length * (width / height))));
    const rows = Math.max(1, Math.ceil(sortedGroups.length / cols));
    const cellW = width / cols;
    const cellH = height / rows;
    sortedGroups.forEach(([gid, members], gIdx) => {
      const gx = (gIdx % cols + 0.5) * cellW;
      const gy = (Math.floor(gIdx / cols) + 0.5) * cellH;
      groupCenters.set(gid, { x: gx, y: gy });
      const rBase = Math.max(18, Math.min(cellW, cellH) * 0.32);
      members.forEach((n, i) => {
        if (members.length === 1) {
          positions.set(n.account_id, { x: gx, y: gy });
        } else {
          const angle = (2 * Math.PI * i) / members.length - Math.PI / 2;
          positions.set(n.account_id, {
            x: gx + rBase * Math.cos(angle),
            y: gy + rBase * Math.sin(angle),
          });
        }
      });
    });
  }

  // Run lightweight bounded Fruchterman-Reingold iterations (fast even at 150 nodes).
  const nCount = nodes.length;
  const iterations = nCount > 120 ? 32 : nCount > 60 ? 50 : 72;
  const nodeIds = nodes.map((n) => n.account_id);
  const idIndex = new Map(nodeIds.map((id, idx) => [id, idx]));
  const x = nodeIds.map((id) => positions.get(id).x);
  const y = nodeIds.map((id) => positions.get(id).y);
  const dispX = new Float64Array(nCount);
  const dispY = new Float64Array(nCount);

  const area = width * height * (sortedGroups.length === 1 ? 0.92 : 0.72);
  const k = Math.sqrt(area / Math.max(nCount, 1));
  const edgePairs = [];
  for (const e of edges) {
    const u = idIndex.get(e.origin_account_id);
    const v = idIndex.get(e.destination_account_id);
    if (u !== undefined && v !== undefined && u !== v) edgePairs.push([u, v]);
  }

  const maxStepInit = Math.min(width, height) * 0.08;
  for (let iter = 0; iter < iterations; iter += 1) {
    dispX.fill(0);
    dispY.fill(0);
    const temp = maxStepInit * (1 - iter / iterations);

    // Repulsion
    for (let i = 0; i < nCount; i += 1) {
      for (let j = i + 1; j < nCount; j += 1) {
        let dx = x[i] - x[j];
        let dy = y[i] - y[j];
        let distSq = dx * dx + dy * dy;
        if (distSq < 1) {
          dx = (i % 2 === 0 ? 1 : -1) * 0.5;
          dy = (j % 2 === 0 ? 1 : -1) * 0.5;
          distSq = dx * dx + dy * dy;
        }
        const dist = Math.sqrt(distSq);
        const force = (k * k) / dist;
        const fx = (dx / dist) * force * 0.45;
        const fy = (dy / dist) * force * 0.45;
        dispX[i] += fx;
        dispY[i] += fy;
        dispX[j] -= fx;
        dispY[j] -= fy;
      }
    }

    // Attraction along real transaction edges
    for (let p = 0; p < edgePairs.length; p += 1) {
      const [u, v] = edgePairs[p];
      const dx = x[u] - x[v];
      const dy = y[u] - y[v];
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const force = (dist * dist) / Math.max(k * 1.1, 1);
      const fx = (dx / dist) * force * 0.3;
      const fy = (dy / dist) * force * 0.3;
      dispX[u] -= fx;
      dispY[u] -= fy;
      dispX[v] += fx;
      dispY[v] += fy;
    }

    // Mild gravity toward cluster center (stronger in Connected Groups mode)
    const grav = groupByCluster ? 0.16 : 0.045;
    for (let i = 0; i < nCount; i += 1) {
      const center = groupCenters.get(nodes[i].group_id || "group_001") || { x: cx, y: cy };
      dispX[i] += (center.x - x[i]) * grav;
      dispY[i] += (center.y - y[i]) * grav;
    }

    const pad = 42;
    for (let i = 0; i < nCount; i += 1) {
      const len = Math.sqrt(dispX[i] * dispX[i] + dispY[i] * dispY[i]) || 1;
      const step = Math.min(len, temp);
      x[i] = Math.max(pad, Math.min(width - pad, x[i] + (dispX[i] / len) * step));
      y[i] = Math.max(pad, Math.min(height - pad, y[i] + (dispY[i] / len) * step));
    }
  }

  for (let i = 0; i < nCount; i += 1) {
    positions.set(nodeIds[i], { x: x[i], y: y[i] });
  }

  // Compute cluster enclosing circles for visual boundaries.
  const clusters = [];
  if (sortedGroups.length > 0) {
    sortedGroups.forEach(([gid, members], idx) => {
      if (members.length < 2) return;
      let sx = 0;
      let sy = 0;
      members.forEach((m) => {
        const p = positions.get(m.account_id);
        sx += p.x;
        sy += p.y;
      });
      const gx = sx / members.length;
      const gy = sy / members.length;
      let maxR = 28;
      members.forEach((m) => {
        const p = positions.get(m.account_id);
        const d = Math.hypot(p.x - gx, p.y - gy);
        if (d + 24 > maxR) maxR = d + 24;
      });
      clusters.push({
        group_id: gid,
        x: gx,
        y: gy,
        r: maxR,
        count: members.length,
        color: colorForGroup(gid, idx),
      });
    });
  }

  return { positions, clusters };
}

export function computeFitTransform(positions, nodeIds, viewWidth, viewHeight, padding = 48) {
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const id of nodeIds) {
    const p = positions.get(id);
    if (!p) continue;
    if (p.x < minX) minX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.x > maxX) maxX = p.x;
    if (p.y > maxY) maxY = p.y;
  }
  if (!Number.isFinite(minX)) return { x: 0, y: 0, k: 1 };
  const bw = Math.max(80, maxX - minX + padding * 2);
  const bh = Math.max(80, maxY - minY + padding * 2);
  const k = Math.max(0.25, Math.min(2.6, Math.min(viewWidth / bw, viewHeight / bh)));
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return {
    k,
    x: viewWidth / 2 - cx * k,
    y: viewHeight / 2 - cy * k,
  };
}

