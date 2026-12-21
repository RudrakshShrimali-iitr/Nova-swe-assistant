// Live per-node timeline powered by persisted JobEvent rows from GET /jobs/{id}/logs.
const STAGES = [
  { key: "queued", label: "Queued" },
  { key: "cloning", label: "Clone repo" },
  { key: "indexing", label: "Index code (RAG)" },
  { key: "planning", label: "Plan" },
  { key: "coding", label: "Code & tools" },
  { key: "testing", label: "Tests" },
  { key: "review", label: "Review" },
  { key: "pr", label: "Pull request" },
];

function normalizeStep(step) {
  return step === "tools" ? "coding" : step;
}

function buildSteps(job, events = []) {
  const { status, tests_passed, test_retries, pr_url } = job;
  const completed = status === "completed";
  const failed = status === "failed";
  const retries = `${test_retries ?? 0} retr${test_retries === 1 ? "y" : "ies"}`;

  const byStage = {};
  let latestStage = null;
  for (const ev of events) {
    const key = normalizeStep(ev.step);
    byStage[key] = ev.message;
    latestStage = key;
  }

  const steps = STAGES.map((stage) => {
    const note = byStage[stage.key] || "";
    const seen = !!note;

    if (stage.key === "queued") {
      return { label: stage.label, state: "done", note };
    }
    if (stage.key === "testing" && completed) {
      return {
        label: stage.label,
        state: tests_passed ? "done" : "error",
        note: `${tests_passed ? "Passed" : "Failing"} · ${retries}`,
      };
    }
    if (stage.key === "pr" && completed) {
      return {
        label: stage.label,
        state: pr_url ? "done" : "skipped",
        note: pr_url ? "" : "None opened (dry-run, local repo, or tests failed)",
        href: pr_url || "",
      };
    }
    if (seen) {
      const isCurrent = !completed && !failed && latestStage === stage.key;
      return { label: stage.label, state: isCurrent ? "active" : "done", note };
    }
    if (completed || failed) {
      return { label: stage.label, state: "skipped", note: "" };
    }
    return { label: stage.label, state: "pending", note: "" };
  });

  steps.push({
    label: failed ? "Failed" : "Finished",
    state: completed ? "done" : failed ? "error" : "pending",
    note: "",
  });

  return steps;
}

export default function Timeline({ job, events = [] }) {
  return (
    <ol className="timeline">
      {buildSteps(job, events).map((s) => (
        <li key={s.label} className={`step ${s.state}`}>
          <span className="dot" aria-hidden="true" />
          <div>
            <div className="step-label">
              {s.href ? (
                <a href={s.href} target="_blank" rel="noreferrer">
                  {s.label} ↗
                </a>
              ) : (
                s.label
              )}
            </div>
            {s.note && <div className="step-note">{s.note}</div>}
          </div>
        </li>
      ))}
    </ol>
  );
}
