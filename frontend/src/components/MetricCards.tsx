import type { ModelMetrics } from '../types';
import { pct } from '../utils';

interface MetricCardsProps {
  metrics: ModelMetrics | null | undefined;
  id?: string;
}

const LABELS: { key: keyof ModelMetrics; label: string; hint: string }[] = [
  { key: 'accuracy', label: 'Accuracy', hint: 'Correct / held-out records' },
  { key: 'precision', label: 'Precision', hint: 'Faulty predicted correctly' },
  { key: 'recall', label: 'Recall', hint: 'Faulty detected' },
  { key: 'f1', label: 'F1 score', hint: 'Precision–recall balance' },
];

export function MetricCards({ metrics, id }: MetricCardsProps) {
  if (!metrics) return <div className="metrics" id={id} data-testid={id} />;
  return (
    <div className="metrics" id={id} data-testid={id}>
      {LABELS.map(({ key, label, hint }) => (
        <div className="metric" key={key} data-metric={key}>
          <small>{label}</small>
          <strong>{pct(metrics[key] as number, 1)}</strong>
          <small>{hint}</small>
        </div>
      ))}
    </div>
  );
}
