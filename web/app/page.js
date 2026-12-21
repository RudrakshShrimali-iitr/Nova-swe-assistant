"use client";

import { useState } from "react";
import JobView from "../components/JobView";
import NewJobForm from "../components/NewJobForm";
import Sidebar from "../components/Sidebar";
import { API_BASE } from "../lib/api";
import { useGithub } from "../lib/useGithub";
import { useActiveJobPolling, useJobEvents, useJobs } from "../lib/useJobs";

export default function DashboardPage() {
  const gh = useGithub();
  const { jobs, error, refresh, upsert } = useJobs(gh.token);
  const [selectedId, setSelectedId] = useState(null);

  const selected = jobs?.find((j) => j.id === selectedId) || null;
  useActiveJobPolling(selected, upsert, gh.token);
  const events = useJobEvents(selected, gh.token);

  function handleCreated(job) {
    upsert(job);
    setSelectedId(job.id);
  }

  return (
    <div className="shell">
      <Sidebar jobs={jobs} selectedId={selectedId} onSelect={setSelectedId} onNew={() => setSelectedId(null)} gh={gh} />

      <main className="workspace">
        {error && (
          <div className="banner error" role="alert">
            <span>{error}</span>
            <button type="button" className="btn-ghost" onClick={refresh}>
              Retry
            </button>
          </div>
        )}

        {selected ? (
          <JobView job={selected} events={events} />
        ) : jobs === null ? (
          <div className="panel">
            <span className="skeleton tall" />
          </div>
        ) : (
          <NewJobForm gh={gh} onCreated={handleCreated} />
        )}

        <p className="muted footnote">API: {API_BASE}</p>
      </main>
    </div>
  );
}
