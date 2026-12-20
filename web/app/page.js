"use client";

import { useEffect, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_NOVA_API || "http://127.0.0.1:8000";

export default function DashboardPage() {
  const [tokenInput, setTokenInput] = useState("");
  const [githubToken, setGithubToken] = useState("");
  const [ghUser, setGhUser] = useState(null);
  const [repos, setRepos] = useState([]);
  const [connecting, setConnecting] = useState(false);

  const [sourceMode, setSourceMode] = useState("github");
  const [selectedRepo, setSelectedRepo] = useState("");
  const [localRepo, setLocalRepo] = useState("sample_repo");
  const [task, setTask] = useState("");
  const [testCommand, setTestCommand] = useState("python -B -m unittest discover -v");
  const [prDryRun, setPrDryRun] = useState(true);

  const [jobs, setJobs] = useState([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  async function loadJobs() {
    try {
      const res = await fetch(`${API_BASE}/jobs`);
      if (res.ok) {
        setJobs(await res.json());
      }
    } catch {
      setError("Cannot reach Nova FastAPI backend on " + API_BASE);
    }
  }

  useEffect(() => {
    const saved = sessionStorage.getItem("nova_gh_token") || "";
    if (saved) {
      setGithubToken(saved);
      connectGitHub(saved);
    }
    loadJobs();
    const timer = setInterval(loadJobs, 3000);
    return () => clearInterval(timer);
  }, []);

  async function connectGitHub(explicitToken) {
    const tokenToUse = (explicitToken ?? tokenInput).trim();
    setConnecting(true);
    setError("");
    try {
      const headers = tokenToUse ? { "X-GitHub-Token": tokenToUse } : {};
      const res = await fetch(`${API_BASE}/github/repos`, { headers });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`);
      }
      setGhUser(data.user);
      setRepos(data.repos || []);
      if (data.repos?.length) {
        setSelectedRepo(data.repos[0].full_name);
        setSourceMode("github");
      }
      if (tokenToUse) {
        setGithubToken(tokenToUse);
        sessionStorage.setItem("nova_gh_token", tokenToUse);
        setTokenInput("");
      }
    } catch (err) {
      setError("GitHub connection failed: " + err.message);
    } finally {
      setConnecting(false);
    }
  }

  function disconnectGitHub() {
    setGhUser(null);
    setRepos([]);
    setSelectedRepo("");
    setGithubToken("");
    sessionStorage.removeItem("nova_gh_token");
    setSourceMode("local");
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!task.trim()) return;
    setSubmitting(true);
    setError("");

    const chosenRepoObj = repos.find((r) => r.full_name === selectedRepo);
    const payload =
      sourceMode === "github" && selectedRepo
        ? {
            repo_root: "",
            github_repo: selectedRepo,
            base_branch: chosenRepoObj?.default_branch || "main",
            task,
            test_command: testCommand,
            pr_dry_run: prDryRun,
          }
        : {
            repo_root: localRepo,
            task,
            test_command: testCommand,
            pr_dry_run: true,
          };

    try {
      const headers = { "Content-Type": "application/json" };
      if (githubToken) {
        headers["X-GitHub-Token"] = githubToken;
      }
      const res = await fetch(`${API_BASE}/jobs`, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      setTask("");
      await loadJobs();
    } catch (err) {
      setError("Failed to submit job: " + err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main>
      <h1>Nova — Multi-Agent SWE Dashboard</h1>
      <p style={{ color: "var(--muted)" }}>
        Connect your GitHub account, pick a repository, and let Nova plan, code, test, and open a PR.
      </p>

      {/* Step 1: GitHub Connection */}
      <div className="card">
        <div className="row" style={{ justifyContent: "space-between" }}>
          <strong>1. Connect GitHub</strong>
          {ghUser && (
            <div className="row">
              {ghUser.avatar_url && (
                <img
                  src={ghUser.avatar_url}
                  alt={ghUser.login}
                  width={24}
                  height={24}
                  style={{ borderRadius: "999px" }}
                />
              )}
              <span>@{ghUser.login} ({repos.length} repos)</span>
              <button type="button" className="btn-secondary" onClick={disconnectGitHub}>
                Disconnect
              </button>
            </div>
          )}
        </div>

        {!ghUser && (
          <div style={{ marginTop: "0.75rem" }}>
            <label>GitHub Personal Access Token (stored in browser session only)</label>
            <div className="row">
              <input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="ghp_... or github_pat_..."
                style={{ marginBottom: 0 }}
              />
              <button
                type="button"
                disabled={connecting}
                onClick={() => connectGitHub()}
                style={{ whiteSpace: "nowrap" }}
              >
                {connecting ? "Connecting..." : "Connect GitHub"}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Step 2: Choose Repo & Submit Task */}
      <form className="card" onSubmit={handleSubmit}>
        <strong style={{ display: "block", marginBottom: "0.75rem" }}>
          2. Choose Repository & Task
        </strong>

        <div className="row" style={{ marginBottom: "0.85rem" }}>
          <button
            type="button"
            className={sourceMode === "github" ? "" : "btn-secondary"}
            onClick={() => setSourceMode("github")}
            disabled={!ghUser}
          >
            GitHub Repository
          </button>
          <button
            type="button"
            className={sourceMode === "local" ? "" : "btn-secondary"}
            onClick={() => setSourceMode("local")}
          >
            Local Folder
          </button>
        </div>

        {sourceMode === "github" && ghUser ? (
          <>
            <label>Select GitHub Repository</label>
            <select value={selectedRepo} onChange={(e) => setSelectedRepo(e.target.value)}>
              {repos.map((r) => (
                <option key={r.full_name} value={r.full_name}>
                  {r.full_name} ({r.default_branch}){r.private ? " [private]" : ""}
                </option>
              ))}
            </select>
          </>
        ) : (
          <>
            <label>Local Repository Path</label>
            <input
              value={localRepo}
              onChange={(e) => setLocalRepo(e.target.value)}
              placeholder="sample_repo"
            />
          </>
        )}

        <label>SWE Task</label>
        <textarea
          rows={3}
          value={task}
          onChange={(e) => setTask(e.target.value)}
          placeholder="e.g., Fix the failing unit test and verify all tests pass."
        />

        <label>Test Command (executed by Tester node)</label>
        <input
          value={testCommand}
          onChange={(e) => setTestCommand(e.target.value)}
        />

        {sourceMode === "github" && ghUser && (
          <label className="row" style={{ marginBottom: "0.85rem", cursor: "pointer" }}>
            <input
              type="checkbox"
              checked={prDryRun}
              onChange={(e) => setPrDryRun(e.target.checked)}
              style={{ width: "auto", margin: 0 }}
            />
            <span>Dry-run PR (commit locally without pushing to GitHub)</span>
          </label>
        )}

        <button type="submit" disabled={submitting}>
          {submitting ? "Submitting..." : "Run Nova Job"}
        </button>
      </form>

      {error && (
        <div className="card" style={{ borderColor: "var(--err)", color: "var(--err)" }}>
          {error}
        </div>
      )}

      <h2>Recent Jobs</h2>
      {jobs.length === 0 && (
        <div className="card" style={{ color: "var(--muted)" }}>
          No jobs yet. Connect GitHub or pick a local repo above!
        </div>
      )}

      {jobs.map((job) => (
        <div key={job.id} className="card">
          <div className="row" style={{ justifyContent: "space-between" }}>
            <strong>
              #{job.id} — {job.repo_root}
            </strong>
            <span className={`badge ${job.status}`}>{job.status}</span>
          </div>
          <p>{job.task}</p>
          <div style={{ fontSize: "0.85rem", color: "var(--muted)", marginBottom: "0.5rem" }}>
            Tests Passed: <strong>{String(job.tests_passed)}</strong> | Retries:{" "}
            <strong>{job.test_retries}</strong>
            {job.pr_url && (
              <>
                {" | "}
                <a href={job.pr_url} target="_blank" rel="noreferrer" style={{ color: "var(--accent)" }}>
                  View PR
                </a>
              </>
            )}
          </div>
          {job.plan && (
            <>
              <label>Planner Output</label>
              <pre>{job.plan}</pre>
            </>
          )}
          {job.final_answer && (
            <>
              <label>Final Summary</label>
              <pre>{job.final_answer}</pre>
            </>
          )}
          {job.error && (
            <pre style={{ borderColor: "var(--err)", color: "var(--err)" }}>{job.error}</pre>
          )}
        </div>
      ))}
    </main>
  );
}
