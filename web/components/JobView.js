import Collapsible from "./Collapsible";
import DiffViewer from "./DiffViewer";
import StatusBadge from "./StatusBadge";
import Timeline from "./Timeline";

export default function JobView({ job, events = [] }) {
  const liveLog = events
    .map((ev) => `[${ev.step}] ${ev.message}`)
    .join("\n");

  return (
    <div className="panel">
      <div className="job-header">
        <div>
          <h2>
            #{job.id} · {job.repo_root}
          </h2>
          <p className="job-task">{job.task}</p>
          {typeof job.cost_usd === "number" && (
            <p className="muted" style={{ fontSize: "0.82rem", margin: "0.25rem 0 0" }}>
              Cost: ${job.cost_usd.toFixed(4)}
            </p>
          )}
        </div>
        <StatusBadge status={job.status} />
      </div>

      <Timeline job={job} events={events} />

      {job.pr_url && (
        <a className="pr-link" href={job.pr_url} target="_blank" rel="noreferrer">
          View pull request ↗
        </a>
      )}

      {job.error && (
        <Collapsible title="Error" tone="error" defaultOpen>
          <pre>{job.error}</pre>
        </Collapsible>
      )}
      {job.final_answer && (
        <Collapsible title="Errors found & summary" defaultOpen>
          <pre>{job.final_answer}</pre>
        </Collapsible>
      )}
      {job.diff && (
        <Collapsible title="Code changes (diff)" defaultOpen>
          <DiffViewer diff={job.diff} />
        </Collapsible>
      )}
      {job.review_markdown && (
        <Collapsible title="Automated review">
          <pre>{job.review_markdown}</pre>
        </Collapsible>
      )}
      {job.plan && (
        <Collapsible title="Planner output">
          <pre>{job.plan}</pre>
        </Collapsible>
      )}
      {liveLog && (
        <Collapsible title={`Execution log (${events.length})`}>
          <pre>{liveLog}</pre>
        </Collapsible>
      )}

      {(job.status === "queued" || job.status === "running") && (
        <p className="muted">Streaming live progress from Nova...</p>
      )}
    </div>
  );
}
