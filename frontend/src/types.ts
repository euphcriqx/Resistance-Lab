export interface Health {
  status: string;
  ngspice_available: boolean;
  feature_schema_version: string;
  reference_resistance_ohm: number;
  active_dataset_id: string | null;
  versions: Record<string, string>;
}

export interface Settings {
  reference_resistance_ohm: number;
  active_dataset_id: string | null;
  feature_schema_version: string;
}

export interface DatasetSummary {
  id: string;
  name: string;
  source: string;
  origin: Record<string, unknown>;
  content_hash: string;
  version: number;
  row_count: number;
  labeled: boolean;
  class_distribution: Record<string, number>;
  created_at: string;
  updated_at: string;
  active: boolean;
}

export interface DatasetRow {
  id: number;
  row_index: number;
  simulation_run_id: string;
  group_id: string;
  seed: number | null;
  severity: string | null;
  label: number | null;
  load_ohms: number;
  contact_resistance_ohms: number | null;
  contact_voltage_v: number;
  current_a: number;
  ideal_contact_voltage_v: number | null;
  ideal_current_a: number | null;
  voltage_noise_mv: number | null;
  current_noise_ma: number | null;
}

export interface DatasetDetail extends DatasetSummary {
  rows: DatasetRow[];
  returned_rows: number;
}

export interface DatasetListResponse {
  datasets: DatasetSummary[];
  active_dataset_id: string | null;
}

export interface FeatureMeta {
  name: string;
  label: string;
}

export interface FeaturePreviewRow {
  row_index: number;
  simulation_run_id: string;
  severity: string | null;
  actual_label: number | null;
  actual_class: string | null;
  features: Record<string, number> | null;
  valid: boolean;
  error: string | null;
}

export interface FeaturePreview {
  dataset_id: string;
  dataset_name: string;
  reference_resistance_ohm: number;
  feature_schema_version: string;
  features: FeatureMeta[];
  total_records: number;
  valid_records: number;
  invalid_records: number;
  invalid_reasons: Record<string, number>;
  class_distribution: Record<string, number>;
  preview: FeaturePreviewRow[];
  preview_total: number;
}

export interface AnalysisDerivedRow {
  row_index: number;
  simulation_run_id: string;
  severity: string | null;
  label: number | null;
  load_ohms: number;
  contact_voltage_v: number;
  current_a: number;
  contact_resistance_ohms: number | null;
  valid: boolean;
  error: string | null;
  estimated_contact_resistance_ohm: number | null;
  load_normalized_resistance: number | null;
  resistance_ratio: number | null;
  contact_power_w: number | null;
}

export interface AnalysisChartRow {
  load_ohms: number;
  severity: string;
  records: number;
  mean_contact_voltage_v: number;
  mean_current_a: number;
  mean_estimated_contact_resistance_ohm: number;
}

export interface AnalysisResult {
  dataset: DatasetSummary;
  reference_resistance_ohm: number;
  summary: {
    total_records: number;
    valid_records: number;
    invalid_records: number;
    invalid_reasons: Record<string, number>;
  };
  severities: string[];
  chart_rows: AnalysisChartRow[];
  derived_rows: AnalysisDerivedRow[];
  derived_total: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface PerLoadMetric {
  load_ohms: number;
  records: number;
  correct: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  actual_normal: number;
  actual_faulty: number;
  predicted_normal: number;
  predicted_faulty: number;
  confusion_matrix: ConfusionMatrix;
}

export interface FeatureImportance {
  feature: string;
  label: string;
  importance: number;
}

export interface TreeNode {
  id: number;
  feature_index: number | null;
  feature: string | null;
  feature_label: string | null;
  threshold: number | null;
  impurity: number;
  samples: number;
  counts: number[];
  value: [number, number];
  predicted_class: number;
  predicted_label: string;
  left: TreeNode | null;
  right: TreeNode | null;
}

export interface DecisionTreeExport {
  node_count: number;
  max_depth: number;
  leaf_count: number;
  class_weighted: boolean;
  root: TreeNode;
}

export interface SplitSummary {
  strategy: string;
  random_seed: number;
  requested_test_percent: number;
  actual_test_percent: number;
  total_records: number;
  train_records: number;
  test_records: number;
  total_groups: number;
  train_groups: number;
  test_groups: number;
  group_overlap_count: number;
  n_splits: number;
  selected_fold: number;
  class_distribution: Record<string, number>;
  train_class_distribution: Record<string, number>;
  test_class_distribution: Record<string, number>;
  grouping: string;
  grouping_rule?: string;
  excluded_invalid_records?: number;
  loads_in_test?: number[];
}

export interface ModelDetail {
  id: string;
  name: string;
  purpose: 'detection' | 'pilot';
  classifier: 'decision_tree' | 'random_forest';
  classifier_display_name: string;
  dataset_id: string;
  dataset_hash: string;
  dataset_version: number;
  created_at: string;
  stale: boolean;
  stale_reason: string | null;
  train_count: number;
  test_count: number;
  hyperparameters: Record<string, unknown>;
  split_config: { test_percent: number; split_seed: number };
  split_summary: SplitSummary;
  feature_config: {
    reference_resistance_ohm: number;
    schema_version: string;
    features: FeatureMeta[];
  };
  library_versions: Record<string, string>;
  classes: { label: number; name: string }[];
  status: string;
  metrics: ModelMetrics | null;
  confusion_matrix: ConfusionMatrix | null;
  per_load: PerLoadMetric[];
  feature_importance: FeatureImportance[] | null;
  tree: DecisionTreeExport | null;
  analytical_summary: string | null;
}

export type ModelSummary = Omit<ModelDetail, 'tree'> & { tree?: DecisionTreeExport | null };

export interface ModelListResponse {
  models: ModelSummary[];
}

export interface HeldOutPrediction {
  row_index: number;
  simulation_run_id: string;
  severity: string | null;
  load_ohms: number;
  split: string;
  actual_label: number;
  actual_class: string;
  predicted_label: number;
  predicted_class: string;
  probability_faulty: number;
  probability_predicted: number;
  correct: boolean;
}

export interface HeldOutPredictionResponse {
  model_id: string;
  counts: {
    total: number;
    correct: number;
    predicted_normal: number;
    predicted_faulty: number;
    actual_normal: number;
    actual_faulty: number;
  };
  predictions: HeldOutPrediction[];
}

export interface MeasurementInput {
  record_id?: string;
  load_ohms: number;
  contact_voltage_v: number;
  current_a: number;
}

export interface UnseenPredictionResult {
  index: number;
  record_id: string;
  input: { load_ohms: number; contact_voltage_v: number; current_a: number };
  features: Record<string, number>;
  predicted_label: number;
  predicted_class: string;
  probability_faulty: number;
  probability_predicted: number;
}

export interface UnseenPredictionResponse {
  model_id: string;
  model_name: string;
  reference_resistance_ohm: number;
  count: number;
  counts: Record<string, number>;
  predictions: UnseenPredictionResult[];
}

export interface TrainingPayload {
  dataset_id: string;
  classifier?: 'decision_tree' | 'random_forest';
  purpose?: 'detection' | 'pilot';
  test_percent?: number;
  split_seed?: number;
  criterion?: 'gini' | 'entropy' | 'log_loss';
  max_depth?: number | null;
  min_samples_split?: number;
  min_samples_leaf?: number;
  max_features?: 'sqrt' | 'log2' | null;
  class_weight?: 'balanced' | null;
  ccp_alpha?: number;
  min_impurity_decrease?: number;
  n_estimators?: number;
}

export interface ReferenceUpdateResponse {
  reference_resistance_ohm: number;
  invalidated_models: number;
  active_dataset_id: string | null;
  feature_schema_version: string;
}

export interface SimulateResponse {
  engine: string;
  rows: Record<string, unknown>[];
  dataset: DatasetSummary;
}
