export const API_BASE = process.env.NEXT_PUBLIC_NOVA_API || "http://127.0.0.1:8000";

const TOKEN_KEY = "nova_gh_token";

// GitHub PAT lives in sessionStorage only (cleared when the tab closes).
export const tokenStore = {
  get() {
    try {
      return sessionStorage.getItem(TOKEN_KEY) || "";
    } catch {
      return "";
    }
  },
  set(t) {
    sessionStorage.setItem(TOKEN_KEY, t);
  },
  clear() {
    sessionStorage.removeItem(TOKEN_KEY);
  },
};

// FastAPI returns `detail` as a string, or a list of validation errors.
function formatDetail(detail) {
  if (!detail) return "";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join("; ");
  return JSON.stringify(detail);
}

async function request(path, { method = "GET", body, token } = {}) {
  const headers = {};
  if (body) headers["Content-Type"] = "application/json";
  if (token) headers["X-GitHub-Token"] = token;

  let res;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new Error(`Cannot reach Nova API at ${API_BASE}`);
  }
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(formatDetail(data?.detail) || `HTTP ${res.status}`);
  return data;
}

export const api = {
  repos: (token) => request("/github/repos", { token }),
  jobs: (token) => request("/jobs", { token }),
  job: (id, token) => request(`/jobs/${id}`, { token }),
  jobLogs: (id, afterId = 0, token) => request(`/jobs/${id}/logs?after_id=${afterId}`, { token }),
  createJob: (payload, token) => request("/jobs", { method: "POST", body: payload, token }),
};
