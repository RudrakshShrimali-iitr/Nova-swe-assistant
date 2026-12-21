"use client";

export default function DiffViewer({ diff }) {
  if (!diff || !diff.trim()) return null;

  const lines = diff.split("\n");

  function classify(line) {
    if (line.startsWith("diff --git ") || line.startsWith("+++ ") || line.startsWith("--- ")) {
      return "diff-file";
    }
    if (line.startsWith("@@")) {
      return "diff-hunk";
    }
    if (line.startsWith("+")) {
      return "diff-add";
    }
    if (line.startsWith("-")) {
      return "diff-del";
    }
    return "diff-ctx";
  }

  return (
    <div className="diff-viewer" role="region" aria-label="Code diff">
      {lines.map((line, i) => (
        <div key={i} className={`diff-line ${classify(line)}`}>
          {line || " "}
        </div>
      ))}
    </div>
  );
}
