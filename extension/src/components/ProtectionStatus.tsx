export function ProtectionStatus() {
  return (
    <section className="status-section" aria-labelledby="protection-status-heading">
      <h2 id="protection-status-heading" className="section-eyebrow">
        Protection Status
      </h2>
      <div className="status-row">
        <span className="status-indicator" aria-hidden="true" />
        <p className="status-label">Ready to protect</p>
      </div>
      <p className="status-description">
        Selected-text scanning is available through the browser context menu.
      </p>
    </section>
  );
}
