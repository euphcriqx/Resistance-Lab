import type { FeatureImportance } from '../types';

export function ImportanceChart({ items }: { items: FeatureImportance[] | null | undefined }) {
  if (!items || !items.length) {
    return <div className="empty-card">Feature importance will appear after training.</div>;
  }
  const maxImportance = Math.max(...items.map((item) => item.importance), 0);
  return (
    <div className="importance-list" role="img" aria-label="Decision tree feature importance" data-testid="importance-chart">
      {items.map((item) => {
        const width = maxImportance > 0 ? (item.importance / maxImportance) * 100 : 0;
        return (
          <div className="importance-row" key={item.feature} data-feature={item.feature}>
            <span title={item.feature}>{item.label}</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.max(0, Math.min(100, width))}%` }} />
            </div>
            <strong>{item.importance.toFixed(4)}</strong>
          </div>
        );
      })}
    </div>
  );
}
