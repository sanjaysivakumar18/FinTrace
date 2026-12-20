export function RiskBadge({ band }) {
  const normalized = (band || "unavailable").toLowerCase();
  const allowed = ["low", "moderate", "elevated", "high", "unavailable"];
  const cls = allowed.includes(normalized) ? normalized : "neutral";
  return <span className={`badge ${cls}`}>{normalized}</span>;
}

export function MlStatusBadge({ ml }) {
  if (!ml) {
    return (
      <span
        className="badge unavailable"
        title="No compatible trained model is available for this dataset."
      >
        ML Unavailable
      </span>
    );
  }
  const isFlagged = ml.predicted_flag === 1;
  if (ml.mode === "unsupervised") {
    return (
      <span className={`badge ${isFlagged ? "elevated" : "neutral"}`}>
        {isFlagged ? "Anomaly Detected" : "Normal (Anomaly)"}
      </span>
    );
  }
  return (
    <span className={`badge ${isFlagged ? "high" : "low"}`}>
      {isFlagged ? "Predicted Fraud" : "Legitimate"}
    </span>
  );
}

export function formatMlProbability(ml) {
  if (!ml) return "N/A";
  if (ml.mode === "unsupervised") return "N/A (Anomaly Score)";
  if (ml.is_calibrated && ml.fraud_probability !== null && ml.fraud_probability !== undefined) {
    return `${(Number(ml.fraud_probability) * 100).toFixed(2)}%`;
  }
  return "N/A (Uncalibrated)";
}

export function formatNumber(val, decimals = 0) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function formatScore(val, decimals = 2) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(decimals);
}

