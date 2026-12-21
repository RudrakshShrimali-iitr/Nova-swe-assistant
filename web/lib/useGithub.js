"use client";

import { useCallback, useEffect, useState } from "react";
import { api, tokenStore } from "./api";

export function useGithub() {
  const [token, setToken] = useState("");
  const [user, setUser] = useState(null);
  const [repos, setRepos] = useState([]);
  const [connecting, setConnecting] = useState(false);
  const [error, setError] = useState("");

  // Resolves true on success. An empty token falls back to the server's GITHUB_TOKEN.
  const connect = useCallback(async (raw) => {
    const t = (raw || "").trim();
    setConnecting(true);
    setError("");
    try {
      const data = await api.repos(t);
      setUser(data.user);
      setRepos(data.repos || []);
      setToken(t);
      if (t) tokenStore.set(t);
      return true;
    } catch (e) {
      tokenStore.clear();
      setError(e.message);
      return false;
    } finally {
      setConnecting(false);
    }
  }, []);

  const disconnect = useCallback(() => {
    tokenStore.clear();
    setToken("");
    setUser(null);
    setRepos([]);
  }, []);

  useEffect(() => {
    const saved = tokenStore.get();
    if (saved) connect(saved);
  }, [connect]);

  return { token, user, repos, connecting, error, connect, disconnect };
}
