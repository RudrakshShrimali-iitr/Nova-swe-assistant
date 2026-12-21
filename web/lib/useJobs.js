"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";

export const isActive = (job) => !!job && (job.status === "queued" || job.status === "running");

// jobs === null means "first load in progress".
export function useJobs(token = "") {
  const [jobs, setJobs] = useState(null);
  const [error, setError] = useState("");

  const refresh = useCallback(async () => {
    try {
      setJobs(await api.jobs(token));
      setError("");
    } catch (e) {
      setError(e.message);
      setJobs((j) => j ?? []);
    }
  }, [token]);

  useEffect(() => {
    refresh();
    const t = setInterval(() => {
      if (!document.hidden) refresh();
    }, 4000);
    return () => clearInterval(t);
  }, [refresh]);

  const upsert = useCallback(
    (job) => setJobs((js) => [job, ...(js || []).filter((j) => j.id !== job.id)].sort((a, b) => b.id - a.id)),
    []
  );

  return { jobs, error, refresh, upsert };
}

// Faster per-job polling (GET /jobs/{id}) while the selected job is still running.
export function useActiveJobPolling(job, upsert, token = "") {
  const id = job?.id;
  const active = isActive(job);
  useEffect(() => {
    if (!active) return;
    const t = setInterval(async () => {
      try {
        upsert(await api.job(id, token));
      } catch {
        /* the list poll surfaces connectivity errors */
      }
    }, 1500);
    return () => clearInterval(t);
  }, [id, active, upsert, token]);
}

// Incrementally fetches persisted per-node JobEvent rows for the selected job.
export function useJobEvents(job, token = "") {
  const id = job?.id;
  const active = isActive(job);
  const [events, setEvents] = useState([]);
  const lastIdRef = useRef(0);

  useEffect(() => {
    setEvents([]);
    lastIdRef.current = 0;
    if (!id) return;

    let cancelled = false;
    async function load() {
      try {
        const batch = await api.jobLogs(id, lastIdRef.current, token);
        if (cancelled || !batch?.length) return;
        lastIdRef.current = batch[batch.length - 1].id;
        setEvents((prev) => [...prev, ...batch]);
      } catch {
        /* ignore transient poll error */
      }
    }

    load();
    if (!active) return () => { cancelled = true; };

    const t = setInterval(load, 1000);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, [id, active, token]);

  return events;
}
