"use client";

import { useMemo, useState } from "react";

const MAX_VISIBLE = 50;

// Searchable combobox with no dependencies. Click or Enter picks the top match.
export default function RepoPicker({ repos, value, onChange }) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = q ? repos.filter((r) => r.full_name.toLowerCase().includes(q)) : repos;
    return list.slice(0, MAX_VISIBLE);
  }, [repos, query]);

  function pick(name) {
    onChange(name);
    setQuery("");
    setOpen(false);
  }

  return (
    <div className="combobox">
      <input
        role="combobox"
        aria-expanded={open}
        aria-controls="repo-listbox"
        aria-autocomplete="list"
        value={open ? query : value}
        placeholder="Search repositories…"
        onFocus={() => {
          setQuery("");
          setOpen(true);
        }}
        onChange={(e) => setQuery(e.target.value)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setOpen(false);
          if (e.key === "Enter" && open) {
            e.preventDefault();
            if (matches[0]) pick(matches[0].full_name);
          }
        }}
      />
      {open && (
        <ul id="repo-listbox" role="listbox" className="combobox-list">
          {matches.length === 0 && <li className="muted pad">No matching repositories</li>}
          {matches.map((r) => (
            <li
              key={r.full_name}
              role="option"
              aria-selected={r.full_name === value}
              className={r.full_name === value ? "active" : ""}
              onMouseDown={(e) => {
                e.preventDefault(); // keep focus so blur doesn't close before click lands
                pick(r.full_name);
              }}
            >
              <span>{r.full_name}</span>
              <span className="muted">
                {r.default_branch}
                {r.private ? " · private" : ""}
              </span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
