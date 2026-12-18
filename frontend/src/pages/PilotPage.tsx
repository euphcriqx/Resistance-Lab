import { useEffect, useState, type FormEvent } from 'react';
import { api } from '../api';
import { ConfusionMatrix } from '../components/ConfusionMatrix';
import { Disclaimer } from '../components/Disclaimer';
import { ImportanceChart } from '../components/ImportanceChart';
import { MetricCards } from '../components/MetricCards';
import { TreeView } from '../components/TreeView';
import { useWorkspace } from '../workspace';
import type { HeldOutPredictionResponse, ModelSummary } from '../types';
import { errorMessage, fmt, formatTimestamp, pct, shortHash } from '../utils';

export function PilotPage() {
  const workspace = useWorkspace();
  const activeId = workspace.activeDataset?.id ?? null;
  const [criterion, setCriterion] = useState<'gini' | 'entropy' | 'log_loss'>('gini');
  const [maxDepth, setMaxDepth] = useState('4');
  const [minSamplesSplit, setMinSamplesSplit] = useState('2');
  const [minSamplesLeaf, setMinSamplesLeaf] = useState('1');
  const [maxFeatures, setMaxFeatures] = useState<'' | 'sqrt' | 'log2'>('');
  const [classWeight, setClassWeight] = useState<'' | 'balanced'>('');
  const [ccpAlpha, setCcpAlpha] = useState('0');
  const [minImpurityDecrease, setMinImpurityDecrease] = useState('0');
  const [testPercent, setTestPercent] = useState('25');
  const [splitSeed, setSplitSeed] = useState('42');
  const [running, setRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);

  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runDetail, setRunDetail] = useState<ModelSummary | null>(null);
  const [runPredictions, setRunPredictions] = useState<HeldOutPredictionResponse | null>(null);
  const [loadingRun, setLoadingRun] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  const pilotRuns = workspace.models.filter(
    (candidate) => candidate.purpose === 'pilot' && candidate.dataset_id === activeId,
  );

  useEffect(() => {
    if (!pilotRuns.length) {
      if (selectedRunId && !workspace.models.some((item) => item.id === selectedRunId && item.purpose === 'pilot')) {
        setSelectedRunId(null);
      }
      return;
    }
    if (!selectedRunId || !pilotRuns.some((item) => item.id === selectedRunId)) {
      setSelectedRunId(pilotRuns[0].id);
    }
  }, [pilotRuns, selectedRunId, workspace.models]);

  useEffect(() => {
    let cancelled = false;
    setRunPredictions(null);
    setLoadError(null);
    if (!selectedRunId) {
      setRunDetail(null);
      return;
    }
    setLoadingRun(true);
    (async () => {
      try {
        const detail = await api.getModel(selectedRunId);
        if (cancelled) return;
        setRunDetail(detail);
        if (!detail.stale) {
          const predictions = await api.getPredictions(selectedRunId);
          if (!cancelled) setRunPredictions(predictions);
        }
      } catch (err) {
        if (!cancelled) {
          setRunDetail(null);
          setLoadError(errorMessage(err));
        }
      } finally {
        if (!cancelled) setLoadingRun(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedRunId, workspace.revision]);

  const runPilot = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setRunError(null);
    if (!activeId) {
      setRunError('Select or import a labeled simulation dataset first.');
      return;
    }
    try {
      const percent = Number(testPercent);
      const seed = Number(splitSeed);
      if (!Number.isFinite(percent) || percent < 10 || percent > 50) {
        throw new Error('Held-out test share must be between 10% and 50%.');
      }
      if (!Number.isInteger(seed) || seed < 0) {
        throw new Error('Split seed must be a nonnegative whole number.');
      }
      let depth: number | null = null;
      if (maxDepth.trim()) {
        depth = Number(maxDepth);
        if (!Number.isInteger(depth) || depth < 1 || depth > 50) {
          throw new Error('Max depth must be a whole number between 1 and 50, or blank for unlimited.');
        }
      }
      const splitValue = Number(minSamplesSplit);
      if (!Number.isInteger(splitValue) || splitValue < 2) {
        throw new Error('Min samples split must be a whole number of at least 2.');
      }
      const leafValue = Number(minSamplesLeaf);
      if (!Number.isInteger(leafValue) || leafValue < 1) {
        throw new Error('Min samples leaf must be a whole number of at least 1.');
      }
      const alpha = Number(ccpAlpha);
      if (!Number.isFinite(alpha) || alpha < 0 || alpha > 1) {
        throw new Error('ccp_alpha must be between 0 and 1.');
      }
      const decrease = Number(minImpurityDecrease);
      if (!Number.isFinite(decrease) || decrease < 0 || decrease > 1) {
        throw new Error('Min impurity decrease must be between 0 and 1.');
      }
      setRunning(true);
      const trained = await api.trainModel({
        dataset_id: activeId,
        classifier: 'decision_tree',
        purpose: 'pilot',
        test_percent: percent,
        split_seed: seed,
        criterion,
        max_depth: depth,
        min_samples_split: splitValue,
        min_samples_leaf: leafValue,
        max_features: maxFeatures || null,
        class_weight: classWeight || null,
        ccp_alpha: alpha,
        min_impurity_decrease: decrease,
      });
      setSelectedRunId(trained.id);
      setRunDetail(trained);
      setRunPredictions(null);
      await workspace.refresh();
      workspace.notify(
        `Pilot experiment completed: ${trained.train_count} training and ${trained.test_count} held-out records.`,
      );
    } catch (err) {
      setRunError(errorMessage(err));
      workspace.notify(`Pilot experiment failed: ${errorMessage(err)}`);
    } finally {
      setRunning(false);
    }
  };

  const stale = Boolean(runDetail?.stale);
  const split = runDetail?.split_summary;
  const dataset = workspace.datasets.find((item) => item.id === runDetail?.dataset_id) ?? workspace.activeDataset;

  let pilotStateText = 'No pilot run for the active dataset. Configure hyperparameters and run an experiment.';
  if (running) pilotStateText = 'Training and evaluating the decision tree pilot…';
  else if (!activeId) pilotStateText = 'No dataset selected. Import or activate a labeled simulation dataset.';
  else if (loadingRun) pilotStateText = 'Loading pilot run…';
  else if (loadError) pilotStateText = `Could not load pilot run: ${loadError}`;
  else if (stale) pilotStateText = `Pilot run is outdated: ${runDetail?.stale_reason ?? 'retrain required.'}`;
  else if (runDetail) {
    pilotStateText = `Trained and tested a Decision Tree with ${runDetail.train_count} training and ${runDetail.test_count} held-out records (seed ${runDetail.split_config.split_seed}).`;
  }

  return (
    <section className="page active" id="pilot">
      <div className="step">
        STEP 05 / 06 · DECISION TREE PILOT <em>SIMULATED RESEARCH EXPERIMENT</em>
      </div>
      <h1>Decision tree pilot</h1>
      <p className="intro">
        Configure Decision Tree hyperparameters, train and test the model on a reproducible
        held-out split, inspect the fitted tree, and compare predictions and metrics.
      </p>
      <Disclaimer />

      <div className="grid2">
        <section className="card" id="pilotConfigCard">
          <h2>Pilot configuration</h2>
          <p className="sub">
            Select the active labeled dataset and configure Scikit-learn DecisionTreeClassifier
            hyperparameters and the grouped evaluation split.
          </p>
          <div className="field" style={{ marginBottom: 10 }}>
            <label htmlFor="pilotDataset">Dataset</label>
            <input
              id="pilotDataset"
              readOnly
              value={
                workspace.activeDataset
                  ? `${workspace.activeDataset.name} · ${workspace.activeDataset.row_count} records`
                  : 'No dataset loaded'
              }
            />
          </div>
          <form onSubmit={runPilot}>
            <div className="formgrid">
              <div className="field">
                <label htmlFor="pilotCriterion">Criterion</label>
                <select
                  id="pilotCriterion"
                  value={criterion}
                  onChange={(event) => setCriterion(event.target.value as 'gini' | 'entropy' | 'log_loss')}
                >
                  <option value="gini">gini</option>
                  <option value="entropy">entropy</option>
                  <option value="log_loss">log_loss</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="pilotMaxDepth">Max depth (blank = unlimited)</label>
                <input
                  id="pilotMaxDepth"
                  type="number"
                  min="1"
                  max="50"
                  step="1"
                  placeholder="unlimited"
                  value={maxDepth}
                  onChange={(event) => setMaxDepth(event.target.value)}
                />
                <small>1–50, or leave blank for an unlimited depth.</small>
              </div>
              <div className="field">
                <label htmlFor="pilotMinSamplesSplit">Min samples split</label>
                <input
                  id="pilotMinSamplesSplit"
                  type="number"
                  min="2"
                  step="1"
                  value={minSamplesSplit}
                  onChange={(event) => setMinSamplesSplit(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="pilotMinSamplesLeaf">Min samples leaf</label>
                <input
                  id="pilotMinSamplesLeaf"
                  type="number"
                  min="1"
                  step="1"
                  value={minSamplesLeaf}
                  onChange={(event) => setMinSamplesLeaf(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="pilotMaxFeatures">Max features</label>
                <select
                  id="pilotMaxFeatures"
                  value={maxFeatures}
                  onChange={(event) => setMaxFeatures(event.target.value as '' | 'sqrt' | 'log2')}
                >
                  <option value="">All features</option>
                  <option value="sqrt">sqrt</option>
                  <option value="log2">log2</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="pilotClassWeight">Class weight</label>
                <select
                  id="pilotClassWeight"
                  value={classWeight}
                  onChange={(event) => setClassWeight(event.target.value as '' | 'balanced')}
                >
                  <option value="">None</option>
                  <option value="balanced">balanced</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="pilotCcpAlpha">Complexity pruning ccp_alpha</label>
                <input
                  id="pilotCcpAlpha"
                  type="number"
                  min="0"
                  max="1"
                  step="0.0001"
                  value={ccpAlpha}
                  onChange={(event) => setCcpAlpha(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="pilotMinImpurityDecrease">Min impurity decrease</label>
                <input
                  id="pilotMinImpurityDecrease"
                  type="number"
                  min="0"
                  max="1"
                  step="0.0001"
                  value={minImpurityDecrease}
                  onChange={(event) => setMinImpurityDecrease(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="pilotTestPercent">Held-out test share (%)</label>
                <input
                  id="pilotTestPercent"
                  type="number"
                  min="10"
                  max="50"
                  step="1"
                  value={testPercent}
                  onChange={(event) => setTestPercent(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="pilotSplitSeed">Split / model random seed</label>
                <input
                  id="pilotSplitSeed"
                  type="number"
                  min="0"
                  step="1"
                  value={splitSeed}
                  onChange={(event) => setSplitSeed(event.target.value)}
                />
              </div>
            </div>
            {runError && (
              <p className="error-text" id="pilotError" role="alert">
                {runError}
              </p>
            )}
            <div className="btnrow">
              <button type="submit" className="btn primary" id="runPilot" disabled={running || !activeId}>
                {running ? 'Running pilot…' : 'Run decision tree pilot'}
              </button>
            </div>
          </form>
          <p className="inline-note">
            Only valid electrical measurements are used as features. Actual sampled resistance and
            severity labels are excluded from model inputs; labels are used only as the supervised
            target. All experiments are persisted in SQLite.
          </p>
        </section>

        <section className="card">
          <div className="section-head">
            <div>
              <h2>Pilot run history</h2>
              <p className="sub">Every experiment is reproducible from the stored split seed and hyperparameters.</p>
            </div>
          </div>
          <div className="pilot-runs">
            <div className="field">
              <label htmlFor="pilotRunSelect">Stored pilot runs for active dataset</label>
              <select
                id="pilotRunSelect"
                disabled={!pilotRuns.length}
                value={selectedRunId ?? ''}
                onChange={(event) => setSelectedRunId(event.target.value || null)}
              >
                {!pilotRuns.length && <option value="">No pilot runs yet</option>}
                {pilotRuns.map((candidate, index) => (
                  <option key={candidate.id} value={candidate.id}>
                    {index === 0 ? 'Latest · ' : ''}
                    {formatTimestamp(candidate.created_at)} · depth{' '}
                    {String(candidate.hyperparameters.max_depth ?? 'unlimited')} · seed{' '}
                    {candidate.split_config.split_seed}
                    {candidate.stale ? ' · OUTDATED' : ''}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <p className="sub" id="pilotState" style={{ marginTop: 10 }}>
            {pilotStateText}
          </p>
          {loadError && <p className="error-text">{loadError}</p>}

          {stale && (
            <div className="stale-alert" role="alert" id="pilotStale">
              <strong>Outdated pilot result invalidated.</strong>{' '}
              {runDetail?.stale_reason ?? 'Retrain the experiment.'} Tree, importances, predictions,
              and metrics are hidden until a new pilot run is trained on current data and feature
              settings.
            </div>
          )}

          {runDetail && split && !stale && (
            <>
              <div className="kvgrid">
                <div className="kv">
                  <small>Dataset size</small>
                  <strong>{dataset ? `${dataset.row_count.toLocaleString()} records` : `${split.total_records} valid`}</strong>
                </div>
                <div className="kv">
                  <small>Class distribution</small>
                  <strong>
                    {split.class_distribution.Normal} Normal · {split.class_distribution['Faulty / Loose']} Faulty
                  </strong>
                </div>
                <div className="kv">
                  <small>Train / test split</small>
                  <strong>
                    {split.train_records} / {split.test_records} · actual {fmt(split.actual_test_percent, 1)}%
                  </strong>
                </div>
                <div className="kv">
                  <small>Random seed</small>
                  <strong>{split.random_seed}</strong>
                </div>
              </div>
              <dl className="detail-list">
                <div>
                  <dt>Criterion</dt>
                  <dd>{String(runDetail.hyperparameters.criterion)}</dd>
                </div>
                <div>
                  <dt>Max depth</dt>
                  <dd>{runDetail.hyperparameters.max_depth === null ? 'Unlimited' : String(runDetail.hyperparameters.max_depth)}</dd>
                </div>
                <div>
                  <dt>Min samples split / leaf</dt>
                  <dd>
                    {String(runDetail.hyperparameters.min_samples_split)} /{' '}
                    {String(runDetail.hyperparameters.min_samples_leaf)}
                  </dd>
                </div>
                <div>
                  <dt>Max features</dt>
                  <dd>{runDetail.hyperparameters.max_features === null ? 'All features' : String(runDetail.hyperparameters.max_features)}</dd>
                </div>
                <div>
                  <dt>Class weight</dt>
                  <dd>{runDetail.hyperparameters.class_weight === null ? 'None' : String(runDetail.hyperparameters.class_weight)}</dd>
                </div>
                <div>
                  <dt>ccp_alpha / min impurity decrease</dt>
                  <dd>
                    {fmt(runDetail.hyperparameters.ccp_alpha as number, 4)} /{' '}
                    {fmt(runDetail.hyperparameters.min_impurity_decrease as number, 4)}
                  </dd>
                </div>
                <div>
                  <dt>Split strategy</dt>
                  <dd>{split.strategy}</dd>
                </div>
                <div>
                  <dt>Groups total / train / test</dt>
                  <dd>
                    {split.total_groups} / {split.train_groups} / {split.test_groups} · overlap{' '}
                    {split.group_overlap_count}
                  </dd>
                </div>
                <div>
                  <dt>Reference resistance R_ref</dt>
                  <dd>{fmt(runDetail.feature_config.reference_resistance_ohm, 4)} Ω</dd>
                </div>
                <div>
                  <dt>Dataset hash</dt>
                  <dd title={runDetail.dataset_hash}>{shortHash(runDetail.dataset_hash)}</dd>
                </div>
              </dl>
            </>
          )}
          {!runDetail && !loadingRun && !loadError && (
            <div className="empty-card" style={{ marginTop: 10 }}>
              No pilot run selected yet. Run an experiment to populate tree, feature importance,
              predictions, and metrics.
            </div>
          )}
        </section>
      </div>

      {runDetail && !stale && (
        <>
          <section className="card section" id="pilotMetricsCard">
            <h2>Simulated pilot evaluation</h2>
            <p className="sub">
              Computed from {runDetail.test_count} held-out records; positive class Faulty / Loose.
              These metrics are a simulated research result, not field validation.
            </p>
            <MetricCards metrics={runDetail.metrics} id="pilotMetrics" />
            {runDetail.analytical_summary && (
              <div className="summary-box" id="pilotSummary">
                <strong>Analytical summary from actual pilot results</strong>
                {runDetail.analytical_summary}
              </div>
            )}
          </section>

          <section className="card section" id="pilotTreeCard">
            <h2>Decision tree visualization</h2>
            <p className="sub">
              Fitted Scikit-learn DecisionTreeClassifier rendered from exported tree nodes (feature
              and threshold per split, impurity, sample count, and class counts).
            </p>
            <TreeView tree={runDetail.tree} />
          </section>

          <div className="twocol section">
            <section className="card">
              <h2>Feature importance</h2>
              <p className="sub">Impurity-based importances from the trained decision tree.</p>
              <ImportanceChart items={runDetail.feature_importance} />
            </section>
            <section className="card">
              <h2>Confusion matrix</h2>
              <p className="sub">Held-out predictions only; positive class Faulty / Loose.</p>
              <ConfusionMatrix matrix={runDetail.confusion_matrix} id="pilotConfusionMatrix" />
            </section>
          </div>

          <section className="card section">
            <h2>Performance by electrical load</h2>
            <p className="sub">Held-out metrics grouped by simulated load resistance.</p>
            <div className="tablewrap">
              <table id="pilotLoadPerformance">
                <thead>
                  <tr>
                    <th>Load (Ω)</th>
                    <th>Records</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1</th>
                    <th>Actual N / F</th>
                  </tr>
                </thead>
                <tbody>
                  {runDetail.per_load.map((row) => (
                    <tr key={row.load_ohms}>
                      <td>{fmt(row.load_ohms, 3)}</td>
                      <td>{row.records}</td>
                      <td>{pct(row.accuracy, 1)}</td>
                      <td>{pct(row.precision, 1)}</td>
                      <td>{pct(row.recall, 1)}</td>
                      <td>{pct(row.f1, 1)}</td>
                      <td>
                        {row.actual_normal} / {row.actual_faulty}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card section" id="pilotPredictionsCard">
            <h2>Held-out test predictions</h2>
            <p className="sub">
              Predictions and probability estimates on the independent held-out partition. Actual
              labels are shown for evaluation only.
            </p>
            {runPredictions ? (
              <>
                <div className="metrics three">
                  <div className="metric">
                    <small>Held-out records</small>
                    <strong>{runPredictions.counts.total}</strong>
                  </div>
                  <div className="metric">
                    <small>Predicted Normal</small>
                    <strong>{runPredictions.counts.predicted_normal}</strong>
                  </div>
                  <div className="metric">
                    <small>Predicted Faulty / Loose</small>
                    <strong>{runPredictions.counts.predicted_faulty}</strong>
                  </div>
                </div>
                <div className="tablewrap" style={{ marginTop: 10 }}>
                  <table id="pilotPredictionsTable">
                    <thead>
                      <tr>
                        <th>Record</th>
                        <th>Load (Ω)</th>
                        <th>Severity</th>
                        <th>Actual</th>
                        <th>Predicted</th>
                        <th>P(Faulty / Loose)</th>
                        <th>P(Predicted)</th>
                        <th>Correct</th>
                      </tr>
                    </thead>
                    <tbody>
                      {runPredictions.predictions.map((prediction) => (
                        <tr key={prediction.row_index}>
                          <td>{prediction.simulation_run_id}</td>
                          <td>{fmt(prediction.load_ohms, 3)}</td>
                          <td>{prediction.severity ?? '—'}</td>
                          <td>
                            <span className={`badge ${prediction.actual_label === 0 ? 'normal' : 'fault'}`}>
                              {prediction.actual_class}
                            </span>
                          </td>
                          <td>
                            <span className={`badge ${prediction.predicted_label === 0 ? 'normal' : 'fault'}`}>
                              {prediction.predicted_class}
                            </span>
                          </td>
                          <td>{pct(prediction.probability_faulty, 1)}</td>
                          <td>{pct(prediction.probability_predicted, 1)}</td>
                          <td>{prediction.correct ? '✓' : '✗'}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <div className="empty-card">Loading held-out predictions…</div>
            )}
          </section>
        </>
      )}
    </section>
  );
}
