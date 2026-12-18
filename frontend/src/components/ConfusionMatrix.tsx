import type { ConfusionMatrix as ConfusionMatrixType } from '../types';

export function ConfusionMatrix({
  matrix,
  positiveLabel = 'Faulty / Loose',
  negativeLabel = 'Normal',
  id = 'confusionMatrix',
}: {
  matrix: ConfusionMatrixType | null | undefined;
  positiveLabel?: string;
  negativeLabel?: string;
  id?: string;
}) {
  if (!matrix) {
    return (
      <div id={id} className="empty-card">
        Confusion matrix will appear after a model is trained and evaluated.
      </div>
    );
  }
  return (
    <table className="confusion" id={id} aria-label="Confusion matrix">
      <thead>
        <tr>
          <th>Actual ↓ / Predicted →</th>
          <th>{negativeLabel}</th>
          <th>{positiveLabel}</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th>{negativeLabel}</th>
          <td data-cell="tn">{matrix.tn}</td>
          <td data-cell="fp">{matrix.fp}</td>
        </tr>
        <tr>
          <th>{positiveLabel}</th>
          <td data-cell="fn">{matrix.fn}</td>
          <td data-cell="tp">{matrix.tp}</td>
        </tr>
      </tbody>
    </table>
  );
}
