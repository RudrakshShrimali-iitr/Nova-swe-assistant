"use client";

import { useState } from "react";

export default function ConnectGithub({ gh }) {
  const [input, setInput] = useState("");

  if (gh.user) {
    return (
      <div className="account">
        {gh.user.avatar_url && <img src={gh.user.avatar_url} alt="" width={28} height={28} className="avatar" />}
        <div className="account-meta">
          <strong>@{gh.user.login}</strong>
          <span>{gh.repos.length} repos</span>
        </div>
        <button type="button" className="btn-ghost" onClick={gh.disconnect}>
          Disconnect
        </button>
      </div>
    );
  }

  async function onSubmit(e) {
    e.preventDefault();
    if (await gh.connect(input)) setInput("");
  }

  return (
    <form className="account column" onSubmit={onSubmit}>
      <label htmlFor="pat">GitHub token (kept in this tab's session only)</label>
      <input
        id="pat"
        type="password"
        autoComplete="off"
        spellCheck={false}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        placeholder="ghp_… or github_pat_…"
      />
      <button type="submit" disabled={gh.connecting}>
        {gh.connecting ? "Connecting…" : input.trim() ? "Connect GitHub" : "Use server token"}
      </button>
      {gh.error && <p className="field-error">{gh.error}</p>}
    </form>
  );
}
