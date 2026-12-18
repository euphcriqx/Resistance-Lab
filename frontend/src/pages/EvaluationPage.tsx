import { useEffect, useState } from 'react';
import { api } from '../api';
import { ConfusionMatrix } from '../components/ConfusionMatrix';
import { MetricCards } from '../components/MetricCards';
import { useWorkspace } from '../workspace';
import type { HeldOutPredictionResponse, ModelSummary } from '../types';
import { errorMessage, fmt, pct, shortHash } from '../utils';

export function EvaluationPage() {
  const workspace = useWorkspace();
  const activeId = workspace.activeDataset?.id ?? null;
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [predictions, setPredictions] = useState<HeldOutPredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!workspace.models.length) {
      setSelectedModelId(null);
      return;
    }
    if (!selectedModelId || !workspace.models.some((item) => item.id === selectedModelId)) {
      setSelectedModelId(workspace.models[0].id);
    }
  }, [workspace.models, selectedModelId]);

  useEffect(() => {
    let cancelled = false;
    setPredictions(null);
    setError(null);
    if (!selectedModelId) {
      setModel(null);
      return;
    }
    setLoading(true);
    (async () => {
      try {
        const detail = await api.getModel(selectedModelId);
        if (cancelled) return;
        setModel(detail);
        if (!detail.stale) {
          const result = await api.getPredictions(selectedModelId);
          if (!cancelled) setPredictions(result);
        }
      } catch (err) {
        if (!cancelled) {
          setModel(null);
          setError(errorMessage(err));
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedModelId, workspace.revision]);

  const stale = Boolean(model?.stale);
  const hasValidEvaluation = Boolean(model && model.metrics && !stale);
  const dataset = workspace.datasets.find((item) => item.id === model?.dataset_id) ?? workspace.activeDataset;
  const split = model?.split_summary;
  const activeOptions = workspace.models;

  let noteText =
    'Evaluation requires a labeled dataset with both classes and a trained classifier. No metrics are fabricated.';
  if (loading) noteText = 'Loading held-out evaluation…';
  else if (error) noteText = `Evaluation unavailable: ${error}`;
  else if (stale) noteText = `Model results invalidated: ${model?.stale_reason ?? 'retrain required.'}`;
  else if (model && model.metrics && split) {
    noteText = `${model.name} · ${model.train_count} training records · ${model.test_count} held-out records. Group split keeps records from a run or seed together (${split.strategy}, seed ${split.random_seed}).`;
  } else if (!activeId) {
    noteText = 'Import a labeled simulation dataset and train a classifier to evaluate held-out performance.';
  } else if (!selectedModelId) {
    noteText = 'No trained model yet. Train a classifier in AI detection or Decision Tree Pilot first.';
  }

  return (
    <section className="page active" id="evaluation">
      <div className="step">
        STEP 04 / 06 · HELD-OUT EVALUATION <em>COMPUTED FROM TRAINED MODEL</em>
      </div>
      <h1>Model evaluation</h1>
      <p className="intro">
        Assess classification performance on held-out imported simulation records using a grouped,
        stratified split.
      </p>
      {activeOptions.length > 0 && (
        <div className="toolbar">
          <div className="field" style={{ minWidth: 330 }}>
            <label htmlFor="evaluationModelSelect">Model to evaluate</label>
            <select
              id="evaluationModelSelect"
              value={selectedModelId ?? ''}
              onChange={(event) => setSelectedModelId(event.target.value || null)}
            >
              {activeOptions.map((item, index) => (
                <option key={item.id} value={item.id}>
                  {index === 0 ? 'Latest · ' : ''}
                  {item.purpose === 'pilot' ? 'Pilot · ' : 'Detection · '}
                  {item.classifier_display_name}
                  {item.stale ? ' (outdated)' : ''} · {item.test_count} held-out
                </option>
              ))}
            </select>
          </div>
          {predictions && model && !stale && (
            <div>
              <span className="chip">Held-out: {predictions.counts.total}</span>
              <span className="chip">Correct: {predictions.counts.correct}</span>
              <span className="chip">Seed: {model.split_config.split_seed}</span>
            </div>
          )}
        </div>
      )}

      <div id="evaluationNote" className={stale ? 'stale-alert' : 'info'} role={stale ? 'alert' : undefined}>
        {noteText}
      </div>
      {stale && model && (
        <div className="stale-alert" role="alert">
          <strong>Outdated results hidden.</strong> {model.stale_reason ?? 'Retrain the classifier.'}{' '}
          Stored metrics, predictions, and analytical summaries are rejected until the model is
          retrained on the current data and feature configuration.
        </div>
      )}

      <MetricCards metrics={hasValidEvaluation ? model?.metrics : null} id="evalMetrics" />

      {model && split && (
        <section className="card section" id="evalDetails">
          <h2>Evaluation dataset and split configuration</h2>
          <p className="sub">
            Details of the held-out data split used to compute the metrics on this page.
          </p>
          <div className="kvgrid">
            <div className="kv" data-testid="kv-dataset-size">
              <small>Dataset size</small>
              <strong>{dataset ? `${dataset.row_count.toLocaleString()} records` : '—'}</strong>
            </div>
            <div className="kv" data-testid="kv-class-distribution">
              <small>Class distribution</small>
              <strong>
                {split.class_distribution.Normal} Normal · {split.class_distribution['Faulty / Loose']} Faulty
              </strong>
            </div>
            <div className="kv" data-testid="kv-split-config">
              <small>Split configuration</small>
              <strong>
                {split.train_records} train / {split.test_records} test · requested{' '}
                {fmt(split.requested_test_percent, 1)}% · actual {fmt(split.actual_test_percent, 1)}%
              </strong>
            </div>
            <div className="kv" data-testid="kv-random-seed">
              <small>Random seed</small>
              <strong>{split.random_seed}</strong>
            </div>
          </div>
          <dl className="detail-list">
            <div>
              <dt>Split strategy</dt>
              <dd>{split.strategy}</dd>
            </div>
            <div>
              <dt>Grouping rule</dt>
              <dd>{split.grouping_rule ?? 'Whole groups remain on one side of the split.'}</dd>
            </div>
            <div>
              <dt>Groups (total / train / test)</dt>
              <dd>
                {split.total_groups} / {split.train_groups} / {split.test_groups}
              </dd>
            </div>
            <div>
              <dt>Group overlap</dt>
              <dd>{split.group_overlap_count} groups</dd>
            </div>
            <div>
              <dt>Train class distribution</dt>
              <dd>
                {split.train_class_distribution.Normal} Normal ·{' '}
                {split.train_class_distribution['Faulty / Loose']} Faulty
              </dd>
            </div>
            <div>
              <dt>Held-out class distribution</dt>
              <dd>
                {split.test_class_distribution.Normal} Normal ·{' '}
                {split.test_class_distribution['Faulty / Loose']} Faulty
              </dd>
            </div>
            <div>
              <dt>Reference resistance R_ref</dt>
              <dd>{fmt(model.feature_config.reference_resistance_ohm, 4)} Ω</dd>
            </div>
            <div>
              <dt>Class positive label</dt>
              <dd>Faulty / Loose</dd>
            </div>
            <div>
              <dt>Excluded invalid records</dt>
              <dd>{split.excluded_invalid_records ?? 0}</dd>
            </div>
            <div>
              <dt>Dataset hash</dt>
              <dd title={model.dataset_hash}>{shortHash(model.dataset_hash)}</dd>
            </div>
          </dl>
        </section>
      )}

      <div className="twocol section">
        <section className="card">
          <h2>Confusion matrix</h2>
          <p className="sub">Positive class: Faulty / Loose. Computed from held-out records only.</p>
          <div id="matrixArea">
            {hasValidEvaluation && model?.confusion_matrix ? (
              <ConfusionMatrix matrix={model.confusion_matrix} id="confusionMatrix" />
            ) : (
              <div className="empty-card">
                {stale ? 'Outdated confusion matrix invalidated. Retrain required.' : 'No evaluation available.'}
              </div>
            )}
          </div>
        </section>

        <section className="card">
          <h2>Performance by electrical load</h2>
          <p className="sub">Metrics are computed from held-out records per load.</p>
          <div className="tablewrap">
            <table id="loadPerformance">
              <thead>
                <tr>
                  <th>Load (Ω)</th>
                  <th>Records</th>
                  <th>Accuracy</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>Actual N / F</th>
                  <th>Predicted N / F</th>
                </tr>
              </thead>
              <tbody>
                {hasValidEvaluation && model?.per_load.length ? (
                  model.per_load.map((row) => (
                    <tr key={row.load_ohms} data-load={row.load_ohms}>
                      <td>{fmt(row.load_ohms, 3)}</td>
                      <td>{row.records}</td>
                      <td>{pct(row.accuracy, 1)}</td>
                      <td>{pct(row.precision, 1)}</td>
                      <td>{pct(row.recall, 1)}</td>
                      <td>{pct(row.f1, 1)}</td>
                      <td>
                        {row.actual_normal} / {row.actual_faulty}
                      </td>
                      <td>
                        {row.predicted_normal} / {row.predicted_faulty}
                      </td>
                    </tr>
                  ))
                ) : (
                  <tr>
                    <td className="empty" colSpan={8}>
                      No evaluation available.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {hasValidEvaluation && model?.analytical_summary && (
        <section className="card section" id="analyticalCard">
          <h2>Analytical summary</h2>
          <p className="sub">
            Generated from the actual held-out metrics, errors, and per-load results above.
          </p>
          <div className="summary-box" id="analyticalSummary">
            <strong>Interpretation of computed results</strong>
            {model.analytical_summary}
          </div>
        </section>
      )}
    </section>
  );
}
