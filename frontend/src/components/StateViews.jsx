export function LoadingState({ message = "Loading..." }) {
  return (
    <div className="state-box">
      <h3>Loading</h3>
      <p>{message}</p>
    </div>
  );
}

export function ErrorState({ title = "Request Failed", message, onRetry }) {
  return (
    <div className="state-box" style={{ borderColor: "rgba(239, 68, 68, 0.4)" }}>
      <h3 style={{ color: "#fca5a5" }}>{title}</h3>
      <p>{message || "Unable to load data."}</p>
      {onRetry && (
        <button type="button" className="btn" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, message, actionLabel, onAction }) {
  return (
    <div className="state-box">
      <h3>{title}</h3>
      <p>{message}</p>
      {actionLabel && onAction && (
        <button type="button" className="btn btn-primary" onClick={onAction}>
          {actionLabel}
        </button>
      )}
    </div>
  );
}

