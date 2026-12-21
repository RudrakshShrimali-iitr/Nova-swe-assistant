// Native <details>: keyboard accessible, no state or dependencies.
export default function Collapsible({ title, defaultOpen = false, tone, children }) {
  return (
    <details className={`collapsible ${tone || ""}`} open={defaultOpen}>
      <summary>{title}</summary>
      <div className="collapsible-body">{children}</div>
    </details>
  );
}
