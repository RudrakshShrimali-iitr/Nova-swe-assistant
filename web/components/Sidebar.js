import ConnectGithub from "./ConnectGithub";

function JobItem({ job, selected, onSelect }) {
  return (
    <li>
      <button
        type="button"
        className={`job-item ${selected ? "selected" : ""}`}
        onClick={() => onSelect(job.id)}
        aria-current={selected ? "true" : undefined}
      >
        <span className={`status-dot ${job.status}`} title={job.status} />
        <span className="job-item-text">
          <span className="job-item-repo">
            #{job.id} · {job.repo_root}
          </span>
          <span className="job-item-task">{job.task}</span>
        </span>
      </button>
    </li>
  );
}

export default function Sidebar({ jobs, selectedId, onSelect, onNew, gh }) {
  return (
    <aside className="sidebar">
      <div className="brand">Nova</div>
      <button type="button" className="new-job" onClick={onNew}>
        + New job
      </button>

      <div className="job-list" role="navigation" aria-label="Job history">
        {jobs === null && (
          <div className="skeletons" aria-label="Loading jobs">
            <span className="skeleton" />
            <span className="skeleton" />
            <span className="skeleton" />
          </div>
        )}
        {jobs?.length === 0 && <p className="muted pad">No jobs yet.</p>}
        {jobs?.length > 0 && (
          <ul>
            {jobs.map((j) => (
              <JobItem key={j.id} job={j} selected={j.id === selectedId} onSelect={onSelect} />
            ))}
          </ul>
        )}
      </div>

      <ConnectGithub gh={gh} />
    </aside>
  );
}
