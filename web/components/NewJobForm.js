"use client";

import { useState } from "react";
import { api } from "../lib/api";
import RepoPicker from "./RepoPicker";

export default function NewJobForm({ gh, onCreated }) {
  const [mode, setMode] = useState("github");
  const [repo, setRepo] = useState("");
  const [localRepo, setLocalRepo] = useState("sample_repo");
  const [task, setTask] = useState("");
  const [testCommand, setTestCommand] = useState("python -B -m unittest discover -v");
  const [dryRun, setDryRun] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");

  const useGithub = mode === "github" && !!gh.user;
  const selectedRepo = repo || gh.repos[0]?.full_name || "";
  const canSubmit = task.trim() && (useGithub ? selectedRepo : localRepo.trim()) && !submitting;

  async function submit(e) {
    e?.preventDefault();
    if (!canSubmit) return;
    setSubmitting(true);
    setError("");

    const meta = gh.repos.find((r) => r.full_name === selectedRepo);
    const payload = useGithub
      ? {
          repo_root: "",
          github_repo: selectedRepo,
          base_branch: meta?.default_branch || "main",
          task: task.trim(),
          test_command: testCommand,
          pr_dry_run: dryRun,
        }
      : { repo_root: localRepo.trim(), task: task.trim(), test_command: testCommand, pr_dry_run: true };

    try {
      const job = await api.createJob(payload, gh.token);
      setTask("");
      onCreated(job);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form className="panel" onSubmit={submit}>
      <h2>New job</h2>

      <div className="tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={mode === "github"}
          className={mode === "github" ? "tab active" : "tab"}
          onClick={() => setMode("github")}
          disabled={!gh.user}
          title={gh.user ? "" : "Connect GitHub in the sidebar first"}
        >
          GitHub repo
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={mode === "local"}
          className={mode === "local" ? "tab active" : "tab"}
          onClick={() => setMode("local")}
        >
          Local folder
        </button>
      </div>

      {useGithub ? (
        <>
          <label>Repository</label>
          <RepoPicker repos={gh.repos} value={selectedRepo} onChange={setRepo} />
        </>
      ) : (
        <>
          <label htmlFor="local">Local repository path (on the API server)</label>
          <input id="local" value={localRepo} onChange={(e) => setLocalRepo(e.target.value)} />
        </>
      )}

      <label htmlFor="task">Task</label>
      <textarea
        id="task"
        rows={4}
        value={task}
        onChange={(e) => setTask(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === "Enter") submit(e);
        }}
        placeholder="e.g. Fix the failing unit test and verify all tests pass.  (Ctrl/⌘+Enter to run)"
      />

      <label htmlFor="tcmd">Test command</label>
      <input id="tcmd" value={testCommand} onChange={(e) => setTestCommand(e.target.value)} />

      {useGithub && (
        <label className="check">
          <input type="checkbox" checked={dryRun} onChange={(e) => setDryRun(e.target.checked)} />
          <span>Dry-run PR (commit locally, don't push)</span>
        </label>
      )}
      {useGithub && !dryRun && (
        <p className="warn-text">Dry-run is off: Nova will push branch nova/job-&lt;id&gt; and open a real PR.</p>
      )}

      {error && <p className="field-error">{error}</p>}

      <button type="submit" disabled={!canSubmit}>
        {submitting ? "Submitting…" : "Run Nova"}
      </button>
    </form>
  );
}
