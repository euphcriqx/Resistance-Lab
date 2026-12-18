import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { api } from '../api';
import type {
  AnalysisResult,
  DatasetDetail,
  DatasetSummary,
  DecisionTreeExport,
  FeaturePreview,
  Health,
  HeldOutPredictionResponse,
  ModelDetail,
  ModelSummary,
  Settings,
  TreeNode,
  UnseenPredictionResponse,
} from '../types';

const NOW = '2026-12-18T12:00:00Z';

function buildTree(): DecisionTreeExport {
  const leaf = (id: number, predicted: number, counts: number[]): TreeNode => ({
    id,
    feature_index: null,
    feature: null,
    feature_label: null,
    threshold: null,
    impurity: 0,
    samples: counts[0] + counts[1],
    counts,
    value: [counts[0], counts[1]],
    predicted_class: predicted,
    predicted_label: predicted === 0 ? 'Normal' : 'Faulty / Loose',
    left: null,
    right: null,
  });
  return {
    node_count: 3,
    max_depth: 1,
    leaf_count: 2,
    class_weighted: false,
    root: {
      id: 0,
      feature_index: 5,
      feature: 'resistance_ratio',
      feature_label: 'Resistance ratio (Ω/Ω)',
      threshold: 12.5,
      impurity: 0.4,
      samples: 8,
      counts: [2, 6],
      value: [2, 6],
      predicted_class: 1,
      predicted_label: 'Faulty / Loose',
      left: leaf(1, 0, [2, 0]),
      right: leaf(2, 1, [0, 6]),
    },
  };
}

const datasetSummary: DatasetSummary = {
  id: 'ds-1',
  name: 'Fixture simulation',
  source: 'CSV import',
  origin: { format: 'csv' },
  content_hash: 'a'.repeat(64),
  version: 1,
  row_count: 12,
  labeled: true,
  class_distribution: { Normal: 3, 'Faulty / Loose': 9 },
  created_at: NOW,
  updated_at: NOW,
  active: true,
};

const datasetRows = [
  {
    id: 1,
    row_index: 0,
    simulation_run_id: 'S001-L6-Normal',
    group_id: 'seed:0',
    seed: 0,
    severity: 'Normal',
    label: 0,
    load_ohms: 6,
    contact_resistance_ohms: 0.05,
    contact_voltage_v: 0.6,
    current_a: 1.0,
    ideal_contact_voltage_v: 0.6,
    ideal_current_a: 1.0,
    voltage_noise_mv: 2,
    current_noise_ma: 2,
  },
  {
    id: 2,
    row_index: 1,
    simulation_run_id: 'S002-L12-Severe loose',
    group_id: 'seed:1',
    seed: 1,
    severity: 'Severe loose',
    label: 1,
    load_ohms: 12,
    contact_resistance_ohms: 0.45,
    contact_voltage_v: 0.43,
    current_a: 0.96,
    ideal_contact_voltage_v: 0.43,
    ideal_current_a: 0.96,
    voltage_noise_mv: 2,
    current_noise_ma: 2,
  },
];

const datasetDetail: DatasetDetail = {
  ...datasetSummary,
  rows: datasetRows,
  returned_rows: 2,
};

const analysisFixture: AnalysisResult = {
  dataset: datasetSummary,
  reference_resistance_ohm: 0.05,
  summary: {
    total_records: 12,
    valid_records: 12,
    invalid_records: 0,
    invalid_reasons: {},
  },
  severities: ['Normal', 'Early loose', 'Moderate loose', 'Severe loose'],
  chart_rows: [6, 12].flatMap((load) =>
    ['Normal', 'Early loose', 'Moderate loose', 'Severe loose'].map((severity, index) => ({
      load_ohms: load,
      severity,
      records: 1,
      mean_contact_voltage_v: 0.2 + index * 0.15 + load * 0.01,
      mean_current_a: 1.9 - index * 0.2 - load * 0.01,
      mean_estimated_contact_resistance_ohm: 0.1 + index * 0.25,
    })),
  ),
  derived_rows: [
    {
      row_index: 0,
      simulation_run_id: 'S001-L6-Normal',
      severity: 'Normal',
      label: 0,
      load_ohms: 6,
      contact_voltage_v: 0.6,
      current_a: 1.0,
      contact_resistance_ohms: 0.05,
      valid: true,
      error: null,
      estimated_contact_resistance_ohm: 0.6,
      load_normalized_resistance: 0.1,
      resistance_ratio: 12,
      contact_power_w: 0.6,
    },
    {
      row_index: 1,
      simulation_run_id: 'S002-L12-Severe loose',
      severity: 'Severe loose',
      label: 1,
      load_ohms: 12,
      contact_voltage_v: 0.43,
      current_a: 0.96,
      contact_resistance_ohms: 0.45,
      valid: true,
      error: null,
      estimated_contact_resistance_ohm: 0.4479166666666667,
      load_normalized_resistance: 0.03732638888888889,
      resistance_ratio: 8.958333333333334,
      contact_power_w: 0.412755,
    },
  ],
  derived_total: 2,
};

const featuresFixture: FeaturePreview = {
  dataset_id: 'ds-1',
  dataset_name: 'Fixture simulation',
  reference_resistance_ohm: 0.05,
  feature_schema_version: 'electrical-v1',
  features: [
    { name: 'contact_voltage_v', label: 'Contact voltage drop (V)' },
    { name: 'current_a', label: 'Current (A)' },
    { name: 'estimated_contact_resistance_ohm', label: 'Estimated contact resistance (Ω)' },
    { name: 'load_ohms', label: 'Load resistance (Ω)' },
    { name: 'load_normalized_resistance', label: 'Load-normalized resistance (Ω/Ω)' },
    { name: 'resistance_ratio', label: 'Resistance ratio (Ω/Ω)' },
    { name: 'contact_power_w', label: 'Contact power dissipation (W)' },
  ],
  total_records: 12,
  valid_records: 12,
  invalid_records: 0,
  invalid_reasons: {},
  class_distribution: { Normal: 3, 'Faulty / Loose': 9, unlabeled: 0 },
  preview: [
    {
      row_index: 0,
      simulation_run_id: 'S001-L6-Normal',
      severity: 'Normal',
      actual_label: 0,
      actual_class: 'Normal',
      features: {
        contact_voltage_v: 0.6,
        current_a: 1.0,
        estimated_contact_resistance_ohm: 0.6,
        load_ohms: 6,
        load_normalized_resistance: 0.1,
        resistance_ratio: 12,
        contact_power_w: 0.6,
      },
      valid: true,
      error: null,
    },
  ],
  preview_total: 12,
};

const baseModel: ModelDetail = {
  id: 'model-det',
  name: 'Decision Tree · Fixture simulation',
  purpose: 'detection',
  classifier: 'decision_tree',
  classifier_display_name: 'Decision Tree',
  dataset_id: 'ds-1',
  dataset_hash: 'a'.repeat(64),
  dataset_version: 1,
  created_at: NOW,
  stale: false,
  stale_reason: null,
  train_count: 8,
  test_count: 4,
  hyperparameters: {
    criterion: 'gini',
    max_depth: 5,
    min_samples_split: 2,
    min_samples_leaf: 1,
    max_features: null,
    class_weight: null,
    ccp_alpha: 0,
    min_impurity_decrease: 0,
    random_state: 42,
  },
  split_config: { test_percent: 25, split_seed: 42 },
  split_summary: {
    strategy: 'StratifiedGroupKFold (Scikit-learn)',
    random_seed: 42,
    requested_test_percent: 25,
    actual_test_percent: 33.333,
    total_records: 12,
    train_records: 8,
    test_records: 4,
    total_groups: 6,
    train_groups: 4,
    test_groups: 2,
    group_overlap_count: 0,
    n_splits: 3,
    selected_fold: 0,
    class_distribution: { Normal: 3, 'Faulty / Loose': 9 },
    train_class_distribution: { Normal: 2, 'Faulty / Loose': 6 },
    test_class_distribution: { Normal: 1, 'Faulty / Loose': 3 },
    grouping: 'Whole groups remain on one side of the split.',
    grouping_rule: 'explicit group_id, else seed, else run prefix',
    excluded_invalid_records: 0,
    loads_in_test: [6, 12],
  },
  feature_config: {
    reference_resistance_ohm: 0.05,
    schema_version: 'electrical-v1',
    features: featuresFixture.features,
  },
  library_versions: { 'scikit-learn': '1.9.1', pandas: '2.3.3', numpy: '2.4.6' },
  classes: [
    { label: 0, name: 'Normal' },
    { label: 1, name: 'Faulty / Loose' },
  ],
  status: 'trained',
  metrics: {
    accuracy: 0.75,
    precision: 1.0,
    recall: 0.6666666666666666,
    f1: 0.8,
    support: 4,
  },
  confusion_matrix: { tn: 1, fp: 0, fn: 1, tp: 2 },
  per_load: [
    {
      load_ohms: 6,
      records: 2,
      correct: 2,
      accuracy: 1,
      precision: 1,
      recall: 1,
      f1: 1,
      actual_normal: 1,
      actual_faulty: 1,
      predicted_normal: 1,
      predicted_faulty: 1,
      confusion_matrix: { tn: 1, fp: 0, fn: 0, tp: 1 },
    },
    {
      load_ohms: 12,
      records: 2,
      correct: 1,
      accuracy: 0.5,
      precision: 1,
      recall: 0.5,
      f1: 0.6666666666666666,
      actual_normal: 0,
      actual_faulty: 2,
      predicted_normal: 1,
      predicted_faulty: 1,
      confusion_matrix: { tn: 0, fp: 0, fn: 1, tp: 1 },
    },
  ],
  feature_importance: [
    { feature: 'resistance_ratio', label: 'Resistance ratio (Ω/Ω)', importance: 0.8 },
    { feature: 'contact_voltage_v', label: 'Contact voltage drop (V)', importance: 0.2 },
  ],
  tree: buildTree(),
  analytical_summary:
    'On 4 independent held-out records, the Decision Tree achieved 75.0% accuracy. The model was fitted on 8 training records; these results describe this simulated experiment only and are not a validated field-deployment measure.',
};

const predictionsFixture: HeldOutPredictionResponse = {
  model_id: 'model-det',
  counts: {
    total: 4,
    correct: 3,
    predicted_normal: 1,
    predicted_faulty: 3,
    actual_normal: 1,
    actual_faulty: 3,
  },
  predictions: [
    {
      row_index: 0,
      simulation_run_id: 'S003-L6-Normal',
      severity: 'Normal',
      load_ohms: 6,
      split: 'test',
      actual_label: 0,
      actual_class: 'Normal',
      predicted_label: 0,
      predicted_class: 'Normal',
      probability_faulty: 0.1,
      probability_predicted: 0.9,
      correct: true,
    },
    {
      row_index: 1,
      simulation_run_id: 'S004-L6-Early loose',
      severity: 'Early loose',
      load_ohms: 6,
      split: 'test',
      actual_label: 1,
      actual_class: 'Faulty / Loose',
      predicted_label: 1,
      predicted_class: 'Faulty / Loose',
      probability_faulty: 0.85,
      probability_predicted: 0.85,
      correct: true,
    },
    {
      row_index: 2,
      simulation_run_id: 'S005-L12-Severe loose',
      severity: 'Severe loose',
      load_ohms: 12,
      split: 'test',
      actual_label: 1,
      actual_class: 'Faulty / Loose',
      predicted_label: 0,
      predicted_class: 'Normal',
      probability_faulty: 0.35,
      probability_predicted: 0.65,
      correct: false,
    },
    {
      row_index: 3,
      simulation_run_id: 'S006-L12-Severe loose',
      severity: 'Severe loose',
      load_ohms: 12,
      split: 'test',
      actual_label: 1,
      actual_class: 'Faulty / Loose',
      predicted_label: 1,
      predicted_class: 'Faulty / Loose',
      probability_faulty: 0.9,
      probability_predicted: 0.9,
      correct: true,
    },
  ],
};

const unseenFixture: UnseenPredictionResponse = {
  model_id: 'model-det',
  model_name: baseModel.name,
  reference_resistance_ohm: 0.05,
  count: 1,
  counts: { Normal: 0, 'Faulty / Loose': 1 },
  predictions: [
    {
      index: 0,
      record_id: 'manual-record',
      input: { load_ohms: 12, contact_voltage_v: 1.2, current_a: 0.8 },
      features: {
        contact_voltage_v: 1.2,
        current_a: 0.8,
        estimated_contact_resistance_ohm: 1.5,
        load_ohms: 12,
        load_normalized_resistance: 0.125,
        resistance_ratio: 30,
        contact_power_w: 0.96,
      },
      predicted_label: 1,
      predicted_class: 'Faulty / Loose',
      probability_faulty: 0.91,
      probability_predicted: 0.91,
    },
  ],
};

const healthFixture: Health = {
  status: 'ok',
  ngspice_available: false,
  feature_schema_version: 'electrical-v1',
  reference_resistance_ohm: 0.05,
  active_dataset_id: 'ds-1',
  versions: {
    python: '3.11.9',
    'scikit-learn': '1.9.1',
    pandas: '2.3.3',
    numpy: '2.4.6',
    fastapi: '0.168.3',
    sqlite: '3.45.0',
  },
};

const settingsFixture: Settings = {
  reference_resistance_ohm: 0.05,
  active_dataset_id: 'ds-1',
  feature_schema_version: 'electrical-v1',
};

function installApiMock(initialModels: ModelSummary[] = [baseModel]) {
  const store = new Map<string, ModelDetail>([[baseModel.id, baseModel]]);
  const models = [...initialModels];
  const listDatasets = vi
    .spyOn(api, 'listDatasets')
    .mockResolvedValue({ datasets: [datasetSummary], active_dataset_id: 'ds-1' });
  vi.spyOn(api, 'getSettings').mockResolvedValue(settingsFixture);
  vi.spyOn(api, 'getHealth').mockResolvedValue(healthFixture);
  const listModels = vi
    .spyOn(api, 'listModels')
    .mockImplementation(async () => ({ models: [...models] }));
  vi.spyOn(api, 'getDataset').mockResolvedValue(datasetDetail);
  vi.spyOn(api, 'getAnalysis').mockResolvedValue(analysisFixture);
  vi.spyOn(api, 'getFeatures').mockResolvedValue(featuresFixture);
  const getModel = vi
    .spyOn(api, 'getModel')
    .mockImplementation(async (modelId: string) => {
      const found = store.get(modelId);
      if (!found) throw new Error('Model not found');
      return found;
    });
  const getPredictions = vi
    .spyOn(api, 'getPredictions')
    .mockResolvedValue(predictionsFixture);
  const predict = vi.spyOn(api, 'predict').mockResolvedValue(unseenFixture);
  const trainModel = vi
    .spyOn(api, 'trainModel')
    .mockImplementation(async (payload) => {
      const model: ModelDetail = {
        ...baseModel,
        id: 'model-pilot',
        name: 'Decision Tree · Fixture simulation',
        purpose: payload.purpose ?? 'detection',
        created_at: '2026-12-18T13:00:00Z',
        hyperparameters: {
          ...baseModel.hyperparameters,
          criterion: payload.criterion ?? 'gini',
          max_depth: payload.max_depth ?? null,
          min_samples_split: payload.min_samples_split ?? 2,
          min_samples_leaf: payload.min_samples_leaf ?? 1,
          max_features: payload.max_features ?? null,
          class_weight: payload.class_weight ?? null,
          ccp_alpha: payload.ccp_alpha ?? 0,
          min_impurity_decrease: payload.min_impurity_decrease ?? 0,
        },
        split_config: {
          test_percent: payload.test_percent ?? 25,
          split_seed: payload.split_seed ?? 42,
        },
      };
      store.set(model.id, model);
      const { tree: _tree, ...summary } = model;
      models.unshift(summary);
      return model;
    });
  vi.spyOn(api, 'activateDataset').mockResolvedValue(datasetSummary);
  const downloadDatasetCsv = vi
    .spyOn(api, 'downloadDatasetCsv')
    .mockResolvedValue(new Blob(['simulation_run_id\nS001\n'], { type: 'text/csv' }));
  return {
    store,
    models,
    listDatasets,
    listModels,
    getModel,
    getPredictions,
    predict,
    trainModel,
    downloadDatasetCsv,
  };
}

beforeEach(() => {
  vi.restoreAllMocks();
});

describe('Resistance Lab workspace', () => {
  it('navigates the workflow with live data, charts, CSV export, predictions, and evaluation', async () => {
    const user = userEvent.setup();
    const mocks = installApiMock();
    const createObjectURL = vi.fn(() => 'blob:export');
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', { value: createObjectURL, configurable: true });
    Object.defineProperty(URL, 'revokeObjectURL', { value: revokeObjectURL, configurable: true });
    const anchorClick = vi
      .spyOn(HTMLAnchorElement.prototype, 'click')
      .mockImplementation(() => undefined);

    render(<App />);

    expect(await screen.findByText('S001-L6-Normal')).toBeInTheDocument();
    expect(screen.getByText(/12 records loaded from CSV import/)).toBeInTheDocument();
    expect(screen.getByText(/ngspice executable not found on server PATH/)).toBeInTheDocument();
    expect(mocks.listDatasets).toHaveBeenCalled();

    // Electrical analysis page with dynamic SVG series and CSV export.
    await user.click(screen.getByRole('button', { name: /Electrical analysis/ }));
    const voltageChart = await screen.findByTestId('voltageChart');
    await waitFor(() => expect(within(voltageChart).getByTestId('line-Normal')).toBeInTheDocument());
    expect(within(voltageChart).getByTestId('line-Early loose')).toBeInTheDocument();
    expect(within(voltageChart).getByTestId('line-Severe loose')).toBeInTheDocument();
    expect(within(screen.getByTestId('currentChart')).getByTestId('line-Normal')).toBeInTheDocument();
    expect(within(screen.getByTestId('resistanceChart')).getByTestId('line-Normal')).toBeInTheDocument();
    expect(screen.getByText('12 records included; no invalid measurements detected.')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Export full dataset (CSV)' }));
    await waitFor(() => expect(mocks.downloadDatasetCsv).toHaveBeenCalledWith('ds-1'));
    expect(createObjectURL).toHaveBeenCalled();
    expect(anchorClick).toHaveBeenCalled();
    expect(await screen.findByText(/Exported the active dataset/)).toBeInTheDocument();

    // AI detection page: real model results, unseen prediction form, and validation.
    await user.click(screen.getByRole('button', { name: /AI detection/ }));
    expect(await screen.findByText(/Decision Tree trained on 8 valid records/)).toBeInTheDocument();
    await waitFor(() => expect(screen.getByTestId('pred-class-0')).toHaveTextContent('Normal'));
    expect(screen.getByTestId('pred-class-2')).toHaveTextContent('Normal');
    expect(screen.getByText('S003-L6-Normal')).toBeInTheDocument();
    expect(screen.getByText(/12 of 12 records have valid electrical features/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Predict connection class' }));
    expect(await screen.findByText('Load resistance, contact voltage drop, and current are required.')).toBeInTheDocument();

    await user.type(screen.getByLabelText('Load resistance (Ω)'), '12');
    await user.type(screen.getByLabelText('Contact ΔV (V)'), '1.2');
    await user.type(screen.getByLabelText('Current (A)'), '0.8');
    await user.click(screen.getByRole('button', { name: 'Predict connection class' }));
    const unseenResult = await screen.findByTestId('unseen-result');
    expect(within(unseenResult).getByText('Faulty / Loose')).toBeInTheDocument();
    expect(within(unseenResult).getByText('91.0%')).toBeInTheDocument();
    expect(within(unseenResult).getByText(/Resistance ratio \(Ω\/Ω\): 30.000000/)).toBeInTheDocument();
    expect(mocks.predict).toHaveBeenCalledWith('model-det', [
      { record_id: 'manual-record', load_ohms: 12, contact_voltage_v: 1.2, current_a: 0.8 },
    ]);

    // Held-out model evaluation page.
    await user.click(screen.getByRole('button', { name: /Model evaluation/ }));
    expect(await screen.findByText('Analytical summary')).toBeInTheDocument();
    const metricCards = document.querySelector('#evalMetrics') as HTMLElement;
    expect(within(metricCards).getByText('75.0%')).toBeInTheDocument();
    expect(within(metricCards).getByText('100.0%')).toBeInTheDocument();
    expect(within(metricCards).getByText('66.7%')).toBeInTheDocument();
    expect(within(metricCards).getByText('80.0%')).toBeInTheDocument();
    const matrix = screen.getByLabelText('Confusion matrix');
    expect(within(matrix).getByText('2')).toBeInTheDocument();
    expect(document.querySelector('#analyticalSummary')).toHaveTextContent('75.0% accuracy');
    expect(screen.getByTestId('kv-dataset-size')).toHaveTextContent('12 records');
    expect(screen.getByTestId('kv-random-seed')).toHaveTextContent('42');
    expect(screen.getByTestId('kv-split-config')).toHaveTextContent('8 train / 4 test');
    expect(document.querySelector('#analyticalSummary')).toHaveTextContent('75.0% accuracy');
    expect(document.querySelector('#loadPerformance')).toHaveTextContent('Load (Ω)');
    expect(document.querySelector('#loadPerformance')).toHaveTextContent('6.000');
    expect(document.querySelector('#loadPerformance')).toHaveTextContent('12.000');

    // Decision Tree Pilot page shows disclaimer, run history, and tree visualization.
    await user.click(screen.getByRole('button', { name: /Decision Tree Pilot/ }));
    expect(await screen.findByTestId('pilot-disclaimer')).toHaveTextContent(
      'not a validated real-world detection system',
    );
    expect(screen.getByText(/No pilot run for the active dataset/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Run decision tree pilot' }));
    const pilotResult = await screen.findByTestId('tree-svg');
    expect(pilotResult).toBeInTheDocument();
    expect(screen.getByTestId('importance-chart')).toBeInTheDocument();
    expect(screen.getByTestId('pilotMetrics')).toHaveTextContent('75.0%');
    expect(within(screen.getByTestId('pilotMetrics')).getByText('Accuracy')).toBeInTheDocument();
    expect(await screen.findByText(/pilot experiment completed/i)).toBeInTheDocument();
    expect(mocks.trainModel).toHaveBeenCalledWith(
      expect.objectContaining({
        dataset_id: 'ds-1',
        classifier: 'decision_tree',
        purpose: 'pilot',
        criterion: 'gini',
        max_depth: 4,
        test_percent: 25,
        split_seed: 42,
      }),
    );
    expect(mocks.trainModel.mock.calls[0][0]).not.toHaveProperty('contact_resistance_ohms');

    // Requirements map summarizes persisted runtime state.
    await user.click(screen.getByRole('button', { name: /Requirements map/ }));
    expect(await screen.findByText('Trained Scikit-learn classifier')).toBeInTheDocument();
    expect(screen.getByText('Decision Tree pilot')).toBeInTheDocument();
    expect(screen.getByText('Simulated research only')).toBeInTheDocument();
    expect(screen.getByText('SQLite single source of truth', { exact: false })).toBeInTheDocument();
    expect(screen.getByText('1.9.1')).toBeInTheDocument();
  });

  it('shows stale warnings and refuses stale model results on detection and pilot pages', async () => {
    const user = userEvent.setup();
    const staleModel: ModelDetail = {
      ...baseModel,
      stale: true,
      stale_reason: 'Reference resistance changed from 0.05 Ω to 0.06 Ω; retrain to update resistance-ratio features.',
      status: 'stale',
      metrics: null,
      confusion_matrix: null,
      per_load: [],
      feature_importance: null,
      tree: null,
      analytical_summary: null,
    };
    const staleSummary: ModelSummary = { ...staleModel };
    delete (staleSummary as { tree?: unknown }).tree;
    const mocks = installApiMock([staleSummary]);
    mocks.store.set(staleModel.id, staleModel);
    mocks.getModel.mockResolvedValue(staleModel);
    const predictionSpy = mocks.getPredictions;

    render(<App />);
    await screen.findByText('S001-L6-Normal');
    await user.click(screen.getByRole('button', { name: /AI detection/ }));
    expect(await screen.findByText(/Model results invalidated:/)).toBeInTheDocument();
    expect(document.querySelector('#detectionStale')).toHaveTextContent(
      'Reference resistance changed from 0.05 Ω to 0.06 Ω',
    );
    expect(predictionSpy).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: /Decision Tree Pilot/ }));
    expect(await screen.findByText(/No pilot run for the active dataset/)).toBeInTheDocument();
  });
});
