import { useState } from "react";
import { login } from "../services/api.js";

export function LoginPage({ onAuthenticated }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const [copiedField, setCopiedField] = useState(null);

  async function handleCopy(field, value) {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedField(field);
      setTimeout(() => {
        setCopiedField((curr) => (curr === field ? null : curr));
      }, 1500);
    } catch {
      // Ignore clipboard permission errors in restricted environments
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const data = await login(username.trim(), password);
      onAuthenticated({ username: data.username, role: data.role });
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", padding: 24 }}>
      <div className="card" style={{ width: "100%", maxWidth: 380, padding: 28 }}>
        <div className="brand" style={{ borderBottom: "none", padding: 0, marginBottom: 16 }}>
          <div className="brand-mark">FT</div>
          <div>
            <div className="brand-title">FinTrace</div>
            <div className="brand-sub">Fraud Intelligence</div>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="stack">
          <div className="field">
            <label htmlFor="fm-user">Username</label>
            <input
              id="fm-user"
              className="input"
              autoComplete="username"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="fm-pass">Password</label>
            <input
              id="fm-pass"
              className="input"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>
          {error && <div className="banner error">{error}</div>}
          <button type="submit" className="btn btn-primary" disabled={submitting}>
            {submitting ? "Signing in..." : "Sign In"}
          </button>
        </form>

        <div
          style={{
            marginTop: 18,
            paddingTop: 14,
            borderTop: "1px solid var(--border-subtle)",
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div className="kv-label">Judge Demo Credentials</div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, fontSize: 12.5 }}>
            <span>
              User ID: <span className="mono">admin</span>
            </span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleCopy("user", "admin")}
            >
              {copiedField === "user" ? "Copied" : "Copy"}
            </button>
          </div>
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, fontSize: 12.5 }}>
            <span>
              Password: <span className="mono">login123</span>
            </span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => handleCopy("password", "login123")}
            >
              {copiedField === "password" ? "Copied" : "Copy"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
