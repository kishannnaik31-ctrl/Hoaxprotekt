interface WorkflowStep {
  number: string;
  title: string;
  detail: string;
  isAction?: boolean;
}

const WORKFLOW_STEPS: WorkflowStep[] = [
  {
    number: '01',
    title: 'Select text',
    detail: 'Offer, course, or claim',
  },
  {
    number: '02',
    title: 'Right-click',
    detail: 'Open context menu',
  },
  {
    number: '03',
    title: 'Scan with Hoaxprotekt',
    detail: 'Check selected text',
    isAction: true,
  },
];

export function ScanInstructions() {
  return (
    <section className="instructions-section" aria-labelledby="scan-instructions-heading">
      <h1
        id="scan-instructions-heading"
        className="editorial-heading instructions-heading"
      >
        Check before you trust.
      </h1>
      <p className="instructions-lead">
        Select suspicious text on any webpage, right-click and choose{' '}
        <strong>Scan with Hoaxprotekt</strong>.
      </p>

      <ol className="steps-list" aria-label="How to check suspicious text">
        {WORKFLOW_STEPS.map((step) => (
          <li
            key={step.number}
            className={
              step.isAction ? 'step-item step-item--action' : 'step-item'
            }
          >
            <span className="step-number">{step.number}</span>
            <div className="step-content">
              <span className="step-title">{step.title}</span>
              <span className="step-detail">{step.detail}</span>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
