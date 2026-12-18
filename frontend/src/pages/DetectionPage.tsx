import { useEffect, useRef, useState, type FormEvent } from 'react';
import { api } from '../api';
import { useWorkspace } from '../workspace';
import type {
  FeaturePreview,
  HeldOutPredictionResponse,
  MeasurementInput,
  ModelSummary,
  UnseenPredictionResponse,
} from '../types';
import { errorMessage, fmt, pct } from '../utils';

export function DetectionPage() {
  const workspace = useWorkspace();
  const activeId = workspace.activeDataset?.id ?? null;
  const [features, setFeatures] = useState<FeaturePreview | null>(null);
  const [algorithm, setAlgorithm] = useState<'decision_tree' | 'random_forest'>('decision_tree');
  const [testPercent, setTestPercent] = useState('25');
  const [splitSeed, setSplitSeed] = useState('42');
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [model, setModel] = useState<ModelSummary | null>(null);
  const [predictions, setPredictions] = useState<HeldOutPredictionResponse | null>(null);
  const [modelError, setModelError] = useState<string | null>(null);
  const [loadingModel, setLoadingModel] = useState(false);

  const [unseenLoad, setUnseenLoad] = useState('');
  const [unseenVoltage, setUnseenVoltage] = useState('');
  const [unseenCurrent, setUnseenCurrent] = useState('');
  const [unseenResult, setUnseenResult] = useState<UnseenPredictionResponse | null>(null);
  const [unseenError, setUnseenError] = useState<string | null>(null);
  const [unseenLoading, setUnseenLoading] = useState(false);
  const [csvResult, setCsvResult] = useState<UnseenPredictionResponse | null>(null);
  const [csvError, setCsvError] = useState<string | null>(null);
  const [csvLoading, setCsvLoading] = useState(false);
  const predictFileRef = useRef<HTMLInputElement>(null);
  const lastDatasetRef = useRef<string | null>(null);

  useEffect(() => {
    if (lastDatasetRef.current !== activeId) {
      lastDatasetRef.current = activeId;
      setSelectedModelId(null);
      setModel(null);
      setPredictions(null);
    }
  }, [activeId]);

  useEffect(() => {
    let cancelled = false;
    if (!activeId) {
      setFeatures(null);
      return;
    }
    api
      .getFeatures(activeId, 500)
      .then((result) => {
        if (!cancelled) setFeatures(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setFeatures(null);
          workspace.notify(`Could not compute feature preview: ${errorMessage(err)}`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [activeId, workspace.revision, workspace.notify]);

  useEffect(() => {
    if (selectedModelId === null) {
      const latest = workspace.models.find((candidate) => candidate.purpose === 'detection');
      if (latest) setSelectedModelId(latest.id);
    }
  }, [workspace.models, selectedModelId]);

  useEffect(() => {
    let cancelled = false;
    setUnseenResult(null);
    setUnseenError(null);
    setCsvResult(null);
    setCsvError(null);
    if (!selectedModelId) {
      setModel(null);
      setPredictions(null);
      setModelError(null);
      return;
    }
    setLoadingModel(true);
    setModelError(null);
    (async () => {
      try {
        const detail = await api.getModel(selectedModelId);
        if (cancelled) return;
        setModel(detail);
        if (detail.stale) {
          setPredictions(null);
          return;
        }
        const heldOut = await api.getPredictions(selectedModelId);
        if (!cancelled) setPredictions(heldOut);
      } catch (err) {
        if (!cancelled) {
          setModel(null);
          setPredictions(null);
          setModelError(errorMessage(err));
        }
      } finally {
        if (!cancelled) setLoadingModel(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selectedModelId, workspace.revision]);

  const trainClassifier = async () => {
    setTrainError(null);
    if (!activeId) {
      setTrainError('Select or import a labeled simulation dataset first.');
      return;
    }
    const percent = Number(testPercent);
    const seed = Number(splitSeed);
    if (!Number.isFinite(percent) || percent < 10 || percent > 50) {
      setTrainError('Held-out test share must be between 10% and 50%.');
      return;
    }
    if (!Number.isInteger(seed) || seed < 0) {
      setTrainError('Split seed must be a nonnegative whole number.');
      return;
    }
    setTraining(true);
    try {
      const trained = await api.trainModel({
        dataset_id: activeId,
        classifier: algorithm,
        purpose: 'detection',
        test_percent: percent,
        split_seed: seed,
      });
      setSelectedModelId(trained.id);
      setModel(trained);
      setPredictions(null);
      await workspace.refresh();
      workspace.notify(
        `Classifier trained on ${trained.train_count} records; predictions generated for ${trained.test_count} held-out records.`,
      );
    } catch (err) {
      setTrainError(errorMessage(err));
      workspace.notify(`Training failed: ${errorMessage(err)}`);
    } finally {
      setTraining(false);
    }
  };

  const predictUnseen = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setUnseenError(null);
    if (!model || model.stale) {
      setUnseenError('Train or select a current classifier before predicting.');
      return;
    }
    if (!unseenLoad.trim() || !unseenVoltage.trim() || !unseenCurrent.trim()) {
      setUnseenError('Load resistance, contact voltage drop, and current are required.');
      return;
    }
    const load = Number(unseenLoad);
    const voltage = Number(unseenVoltage);
    const current = Number(unseenCurrent);
    if (!Number.isFinite(load) || load <= 0) {
      setUnseenError('Load resistance must be a finite number greater than zero.');
      return;
    }
    if (!Number.isFinite(voltage) || voltage < 0) {
      setUnseenError('Contact voltage drop must be a finite, nonnegative number.');
      return;
    }
    if (!Number.isFinite(current) || current <= 0) {
      setUnseenError('Current must be a finite number greater than zero.');
      return;
    }
    const record: MeasurementInput = {
      record_id: 'manual-record',
      load_ohms: load,
      contact_voltage_v: voltage,
      current_a: current,
    };
    setUnseenLoading(true);
    try {
      const result = await api.predict(model.id, [record]);
      setUnseenResult(result);
    } catch (err) {
      setUnseenResult(null);
      setUnseenError(errorMessage(err));
    } finally {
      setUnseenLoading(false);
    }
  };

  const predictCsvFile = async (file: File | undefined) => {
    if (!file || !model || model.stale) return;
    setCsvError(null);
    setCsvLoading(true);
    try {
      const result = await api.predictCsv(model.id, file);
      setCsvResult(result);
    } catch (err) {
      setCsvResult(null);
      setCsvError(errorMessage(err));
    } finally {
      setCsvLoading(false);
    }
  };

  const featureLabels =
    features?.features ??
    [
      'Contact voltage drop (V)',
      'Current (A)',
      'Estimated contact resistance (Ω)',
      'Load resistance (Ω)',
      'Load-normalized resistance (Ω/Ω)',
      'Resistance ratio (Ω/Ω)',
      'Contact power dissipation (W)',
    ].map((label, index) => ({ name: `feature-${index}`, label }));

  const stale = Boolean(model?.stale);
  let statusText = 'No trained model. Import a labeled dataset and train a classifier.';
  if (training) statusText = 'Training classifier on valid electrical features…';
  else if (!activeId) statusText = 'No dataset selected. Import a simulation dataset first.';
  else if (loadingModel) statusText = 'Loading model status…';
  else if (modelError) statusText = `Could not load model: ${modelError}`;
  else if (stale) statusText = `Model results invalidated: ${model?.stale_reason ?? 'retrain required.'}`;
  else if (model) {
    const datasetName = workspace.datasets.find((item) => item.id === model.dataset_id)?.name ?? 'active dataset';
    statusText = `${model.classifier_display_name} trained on ${model.train_count} valid records; ${model.test_count} held-out records from ${datasetName}.`;
  } else if (activeId) {
    statusText = 'Dataset ready. No trained model for this dataset yet.';
  }

  const singlePrediction = unseenResult?.predictions[0] ?? null;

  return (
    <section className="page active" id="detection">
      <div className="step">
        STEP 03 / 06 · MODEL INFERENCE <em>TRAINED ON ACTIVE DATASET</em>
      </div>
      <h1>AI detection</h1>
      <p className="intro">
        Train a Scikit-learn classifier on electrical features from the imported labeled simulation
        dataset, then classify held-out and unseen measurements.
      </p>
      <div className="grid2">
        <section className="card">
          <h2>Detection setup</h2>
          <p className="sub">
            Choose a labeled dataset and train a classifier before making predictions.
          </p>
          <div className="field">
            <label htmlFor="datasetSelect">Simulation dataset</label>
            <select
              id="datasetSelect"
              disabled={!workspace.datasets.length || training}
              value={activeId ?? ''}
              onChange={(event) => {
                const id = event.target.value;
                if (!id) return;
                workspace.activateDataset(id).catch((err) => {
                  workspace.notify(`Could not activate dataset: ${errorMessage(err)}`);
                });
              }}
            >
              {!workspace.datasets.length && <option value="">No datasets loaded</option>}
              {workspace.datasets.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name} · {dataset.row_count} records
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ marginTop: 10 }}>
            <label htmlFor="algorithm">Classifier</label>
            <select
              id="algorithm"
              value={algorithm}
              onChange={(event) => setAlgorithm(event.target.value as 'decision_tree' | 'random_forest')}
            >
              <option value="decision_tree">Decision Tree</option>
              <option value="random_forest">Random Forest</option>
            </select>
          </div>
          <div className="formgrid" style={{ marginTop: 10 }}>
            <div className="field">
              <label htmlFor="testPercent">Held-out test share (%)</label>
              <input
                id="testPercent"
                type="number"
                min="10"
                max="50"
                step="1"
                value={testPercent}
                onChange={(event) => setTestPercent(event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="splitSeed">Split random seed</label>
              <input
                id="splitSeed"
                type="number"
                min="0"
                step="1"
                value={splitSeed}
                onChange={(event) => setSplitSeed(event.target.value)}
              />
            </div>
          </div>
          {trainError && (
            <p className="error-text" id="trainError" role="alert">
              {trainError}
            </p>
          )}
          <div className="btnrow">
            <button
              type="button"
              className="btn primary"
              id="trainModel"
              disabled={training || !activeId}
              onClick={trainClassifier}
            >
              {training ? 'Training…' : 'Train classifier'}
            </button>
          </div>
          <p className="sub" id="modelState" style={{ marginTop: 9 }}>
            {statusText}
          </p>
          <p className="inline-note">
            Training uses grouped stratified splitting: records sharing a run/seed group stay
            together in either training or testing. Actual sampled contact resistance and labels are
            never model inputs.
          </p>
        </section>

        <section className="card">
          <div className="section-head">
            <div>
              <h2>Classification result</h2>
              <p className="sub">
                Held-out predictions and probability estimates from the trained model.
              </p>
            </div>
            {workspace.models.filter((candidate) => candidate.purpose === 'detection').length > 0 && (
              <div className="field" style={{ minWidth: 200 }}>
                <label htmlFor="detectionModelSelect">Detection model</label>
                <select
                  id="detectionModelSelect"
                  value={selectedModelId ?? ''}
                  onChange={(event) => setSelectedModelId(event.target.value || null)}
                >
                  {workspace.models
                    .filter((candidate) => candidate.purpose === 'detection')
                    .map((candidate, index) => (
                      <option key={candidate.id} value={candidate.id}>
                        {index === 0 ? 'Latest · ' : ''}
                        {candidate.classifier_display_name}
                        {candidate.stale ? ' (outdated)' : ''} · {candidate.test_count} held-out
                      </option>
                    ))}
                </select>
              </div>
            )}
          </div>

          {stale && (
            <div className="stale-alert" role="alert" id="detectionStale">
              <strong>Model results invalidated.</strong> {model?.stale_reason ?? 'Retrain the classifier.'}
            </div>
          )}

          <div id="inference" className={!predictions && !stale ? 'empty' : undefined}>
            {!predictions && !stale && (
              <>{activeId ? 'Train a classifier or select a detection model.' : 'Import labeled simulation rows and train a model.'}</>
            )}
            {stale && <>Retrain the classifier to generate updated predictions and counts.</>}
            {predictions && !stale && (
              <>
                <div className="metrics three" id="predictionCounts">
                  <div className="metric">
                    <small>Held-out records</small>
                    <strong>{predictions.counts.total}</strong>
                    <small>{predictions.counts.correct} correctly classified</small>
                  </div>
                  <div className="metric">
                    <small>Predicted Normal</small>
                    <strong>{predictions.counts.predicted_normal}</strong>
                    <small>Actual Normal: {predictions.counts.actual_normal}</small>
                  </div>
                  <div className="metric">
                    <small>Predicted Faulty / Loose</small>
                    <strong>{predictions.counts.predicted_faulty}</strong>
                    <small>Actual Faulty: {predictions.counts.actual_faulty}</small>
                  </div>
                </div>
                <p className="inline-note">
                  Probabilities are positive-class estimates from the trained classifier&apos;s
                  predict_proba output. Target labels are shown for held-out evaluation only.
                </p>
                <div className="tablewrap" style={{ marginTop: 9 }}>
                  <table id="predictionTable">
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
                      {predictions.predictions.map((prediction) => (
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
                            <span
                              className={`badge ${prediction.predicted_label === 0 ? 'normal' : 'fault'}`}
                              data-testid={`pred-class-${prediction.row_index}`}
                            >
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
            )}
          </div>

          {model && !stale && (
            <div className="result-box" id="unseenSection">
              <h3>Classify unseen measurements</h3>
              <p className="sub">
                Enter only electrical measurements. The model derives all seven features using
                R_ref = {fmt(model.feature_config.reference_resistance_ohm, 4)} Ω. Ground-truth
                labels and actual sampled resistance are not accepted as inputs.
              </p>
              <form className="predict-form" onSubmit={predictUnseen}>
                <div className="field">
                  <label htmlFor="predictLoad">Load resistance (Ω)</label>
                  <input
                    id="predictLoad"
                    type="number"
                    min="0.000001"
                    step="any"
                    placeholder="e.g. 12"
                    value={unseenLoad}
                    onChange={(event) => setUnseenLoad(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="predictVoltage">Contact ΔV (V)</label>
                  <input
                    id="predictVoltage"
                    type="number"
                    min="0"
                    step="any"
                    placeholder="e.g. 0.42"
                    value={unseenVoltage}
                    onChange={(event) => setUnseenVoltage(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="predictCurrent">Current (A)</label>
                  <input
                    id="predictCurrent"
                    type="number"
                    min="0.000001"
                    step="any"
                    placeholder="e.g. 0.95"
                    value={unseenCurrent}
                    onChange={(event) => setUnseenCurrent(event.target.value)}
                  />
                </div>
                <button type="submit" className="btn primary" id="predictUnseen" disabled={unseenLoading}>
                  {unseenLoading ? 'Classifying…' : 'Predict connection class'}
                </button>
              </form>
              {unseenError && (
                <p className="error-text" id="unseenError" role="alert">
                  {unseenError}
                </p>
              )}
              {singlePrediction && (
                <div className="result-box" id="unseenResult" data-testid="unseen-result">
                  <div className="result-head">
                    <span className={`badge ${singlePrediction.predicted_label === 0 ? 'normal' : 'fault'}`}>
                      {singlePrediction.predicted_class}
                    </span>
                    <span className="inline-note">Record {singlePrediction.record_id}</span>
                  </div>
                  <div className="result-big">{pct(singlePrediction.probability_predicted, 1)}</div>
                  <div className="inline-note">
                    probability assigned to predicted class · P(Faulty / Loose) ={' '}
                    {pct(singlePrediction.probability_faulty, 1)}
                  </div>
                  <div className="prob-track" aria-hidden="true">
                    <div
                      className={`prob-fill ${singlePrediction.predicted_label === 0 ? 'normal' : ''}`}
                      style={{ width: `${Math.min(100, Math.max(0, singlePrediction.probability_faulty * 100))}%` }}
                    />
                  </div>
                  <div style={{ marginTop: 8 }}>
                    {featureLabels.map((feature) => (
                      <span className="chip" key={feature.name}>
                        {feature.label}: {fmt(singlePrediction.features[feature.name], 6)}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div className="file-row">
                <input
                  ref={predictFileRef}
                  id="predictFileInput"
                  type="file"
                  accept=".csv,text/csv"
                  hidden
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    void predictCsvFile(file);
                    event.target.value = '';
                  }}
                />
                <button
                  type="button"
                  className="btn"
                  id="predictCsvBtn"
                  disabled={csvLoading}
                  onClick={() => predictFileRef.current?.click()}
                >
                  {csvLoading ? 'Classifying CSV…' : 'Predict from CSV'}
                </button>
                <span className="inline-note">
                  Required columns: load_ohms, contact_voltage_v, current_a (extra columns ignored).
                </span>
              </div>
              {csvError && (
                <p className="error-text" id="csvPredictError" role="alert">
                  {csvError}
                </p>
              )}
              {csvResult && (
                <div style={{ marginTop: 10 }}>
                  <p className="sub" id="csvPredictSummary">
                    Classified {csvResult.count} unseen record(s): {csvResult.counts.Normal ?? 0}{' '}
                    Normal, {csvResult.counts['Faulty / Loose'] ?? 0} Faulty / Loose.
                  </p>
                  <div className="pred-table-scroll">
                    <table id="csvPredictionTable">
                      <thead>
                        <tr>
                          <th>Record</th>
                          <th>Load (Ω)</th>
                          <th>Predicted</th>
                          <th>P(Faulty / Loose)</th>
                          <th>P(Predicted)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {csvResult.predictions.slice(0, 1000).map((prediction) => (
                          <tr key={`${prediction.index}-${prediction.record_id}`}>
                            <td>{prediction.record_id}</td>
                            <td>{fmt(prediction.input.load_ohms, 3)}</td>
                            <td>
                              <span
                                className={`badge ${prediction.predicted_label === 0 ? 'normal' : 'fault'}`}
                              >
                                {prediction.predicted_class}
                              </span>
                            </td>
                            <td>{pct(prediction.probability_faulty, 1)}</td>
                            <td>{pct(prediction.probability_predicted, 1)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <section className="card section">
        <div className="section-head">
          <div>
            <h2>Classifier input preview</h2>
            <p className="sub">
              Seven electrical input features are derived from measurements using float64
              arithmetic. Actual severity is the supervised target only and is never a feature.
            </p>
          </div>
          {features && (
            <div>
              <span className="chip">Valid: {features.valid_records}</span>
              <span className="chip">Excluded: {features.invalid_records}</span>
              <span className="chip">R_ref: {fmt(features.reference_resistance_ohm, 4)} Ω</span>
            </div>
          )}
        </div>
        <p className="inline-note" id="featureCounts">
          {features
            ? `${features.valid_records} of ${features.total_records} records have valid electrical features; ` +
              `${features.invalid_records} excluded. Class distribution: ` +
              `${features.class_distribution.Normal ?? 0} Normal, ` +
              `${features.class_distribution['Faulty / Loose'] ?? 0} Faulty / Loose` +
              (features.class_distribution.unlabeled
                ? `, ${features.class_distribution.unlabeled} unlabeled.`
                : '.')
            : 'No feature rows available. Import a dataset to preview model inputs.'}
        </p>
        <div className="tablewrap" style={{ marginTop: 10 }}>
          <table id="featureTable">
            <thead>
              <tr>
                <th>Record</th>
                {featureLabels.map((feature) => (
                  <th key={feature.name}>{feature.label}</th>
                ))}
                <th>Target label</th>
              </tr>
            </thead>
            <tbody>
              {!features || features.preview.length === 0 ? (
                <tr>
                  <td className="empty" colSpan={9}>
                    No valid electrical input rows.
                  </td>
                </tr>
              ) : (
                features.preview.map((row) => (
                  <tr key={row.row_index}>
                    <td>{row.simulation_run_id}</td>
                    {featureLabels.map((feature) => (
                      <td key={feature.name}>{fmt(row.features?.[feature.name], 9)}</td>
                    ))}
                    <td>
                      {row.actual_class ? (
                        <span className={`badge ${row.actual_label === 0 ? 'normal' : 'fault'}`}>
                          {row.actual_class}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        {features && features.preview_total > features.preview.length && (
          <p className="inline-note">
            Showing the first {features.preview.length} of {features.preview_total} valid feature
            rows.
          </p>
        )}
      </section>
    </section>
  );
}
