export function HorizontalBarList({ items, emptyMessage = "No data available." }) {
  if (!items || items.length === 0) {
    return <p className="card-sub">{emptyMessage}</p>;
  }
  const maxVal = Math.max(...items.map((i) => Number(i.value) || 0), 1);
  return (
    <div className="stack">
      {items.map((item) => {
        const val = Number(item.value) || 0;
        const pct = Math.min(100, Math.max(0, (val / maxVal) * 100));
        return (
          <div className="bar-row" key={item.label}>
            <span className="mono" style={{ color: "var(--text-secondary)", fontSize: 11.5, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={item.label}>
              {item.label}
            </span>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: `${pct}%`, background: item.color || "var(--accent)" }}
              />
            </div>
            <span className="mono" style={{ textAlign: "right", color: "var(--text-primary)" }}>
              {val.toLocaleString()}
            </span>
          </div>
        );
      })}
    </div>
  );
}

/**
 * Diverging horizontal bar chart for SHAP feature contributions.
 * Positive contributions push risk up (crimson); negative pull risk down (emerald).
 */
export function ShapDivergingChart({ contributions }) {
  if (!contributions || contributions.length === 0) {
    return <p className="card-sub">No feature contributions available.</p>;
  }
  const maxAbs = Math.max(...contributions.map((c) => Math.abs(c.contribution || 0)), 0.0001);

  return (
    <div className="stack">
      {contributions.map((c) => {
        const val = Number(c.contribution) || 0;
        const widthPct = Math.min(50, (Math.abs(val) / maxAbs) * 50);
        const isPos = val >= 0;
        return (
          <div
            key={c.feature_name}
            style={{
              display: "grid",
              gridTemplateColumns: "minmax(130px, 190px) minmax(0, 1fr) 92px",
              alignItems: "center",
              gap: 10,
              fontSize: 12,
            }}
          >
            <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={`${c.feature_name} = ${c.feature_value}`}>
              <span className="mono" style={{ color: "var(--text-primary)" }}>{c.feature_name}</span>
              <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                val: {c.feature_value ?? "null"}
              </div>
            </div>
            <div
              style={{
                position: "relative",
                height: 16,
                background: "var(--bg-app)",
                border: "1px solid var(--border-subtle)",
                borderRadius: 4,
              }}
            >
              <div
                style={{
                  position: "absolute",
                  left: "50%",
                  top: 0,
                  bottom: 0,
                  width: 1,
                  background: "var(--border)",
                }}
              />
              <div
                style={{
                  position: "absolute",
                  top: 2,
                  bottom: 2,
                  borderRadius: 2,
                  background: isPos ? "#ef4444" : "#10b981",
                  left: isPos ? "50%" : `${50 - widthPct}%`,
                  width: `${widthPct}%`,
                }}
              />
            </div>
            <span
              className="mono"
              style={{
                textAlign: "right",
                color: isPos ? "#fca5a5" : "#6ee7b7",
                fontWeight: 600,
              }}
            >
              {isPos ? "+" : ""}
              {val.toFixed(4)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

