import type {
  AnalysisResult,
  DatasetDetail,
  DatasetListResponse,
  DatasetSummary,
  FeaturePreview,
  Health,
  HeldOutPredictionResponse,
  MeasurementInput,
  ModelDetail,
  ModelListResponse,
  ModelSummary,
  ReferenceUpdateResponse,
  Settings,
  SimulateResponse,
  TrainingPayload,
  UnseenPredictionResponse,
} from './types';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '');

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

export class ApiError extends Error {
  status: number;
  details: unknown;

  constructor(message: string, status: number, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((entry) => {
        if (entry && typeof entry === 'object') {
          const item = entry as { loc?: unknown[]; msg?: string; type?: string };
          const location = Array.isArray(item.loc) ? item.loc.filter((part) => part !== 'body').join('.') : '';
          return `${location ? `${location}: ` : ''}${item.msg ?? item.type ?? 'Invalid value'}`;
        }
        return String(entry);
      })
      .join('; ');
  }
  if (detail && typeof detail === 'object') {
    try {
      return JSON.stringify(detail);
    } catch {
      return 'Request failed.';
    }
  }
  return 'Request failed.';
}

async function parseError(response: Response): Promise<ApiError> {
  const text = await response.text();
  let message = text || `Request failed with status ${response.status}.`;
  let details: unknown = undefined;
  const contentType = response.headers.get('content-type') ?? '';
  if (contentType.includes('text/html') || /^\s*<!doctype html/i.test(text)) {
    message = `The API returned an HTML page (HTTP ${response.status}). Check the backend URL and deployment settings.`;
    return new ApiError(message, response.status);
  }
  try {
    const parsed = JSON.parse(text) as { detail?: unknown; errors?: unknown };
    if (parsed.detail !== undefined) message = formatDetail(parsed.detail);
    details = parsed.errors;
  } catch {
    // Plain-text error body.
  }
  return new ApiError(message, response.status, details);
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), options);
  } catch {
    throw new ApiError('Cannot reach the Resistance Lab backend. Start the FastAPI server.', 0);
  }
  if (!response.ok) {
    throw await parseError(response);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

function jsonRequest(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

export const api = {
  getHealth(): Promise<Health> {
    return request<Health>('/api/health');
  },

  getSettings(): Promise<Settings> {
    return request<Settings>('/api/settings');
  },

  updateReferenceResistance(value: number): Promise<ReferenceUpdateResponse> {
    return request<ReferenceUpdateResponse>(
      '/api/settings/reference-resistance',
      jsonRequest('PUT', { value }),
    );
  },

  listDatasets(): Promise<DatasetListResponse> {
    return request<DatasetListResponse>('/api/datasets');
  },

  getDataset(datasetId: string, limit = 1000): Promise<DatasetDetail> {
    return request<DatasetDetail>(`/api/datasets/${encodeURIComponent(datasetId)}?limit=${limit}`);
  },

  async importDataset(file: File, name?: string): Promise<DatasetSummary> {
    const form = new FormData();
    form.append('file', file);
    if (name) form.append('name', name);
    return request<DatasetSummary>('/api/datasets/import', { method: 'POST', body: form });
  },

  async replaceDataset(datasetId: string, file: File): Promise<DatasetSummary> {
    const form = new FormData();
    form.append('file', file);
    return request<DatasetSummary>(`/api/datasets/${encodeURIComponent(datasetId)}/import`, {
      method: 'PUT',
      body: form,
    });
  },

  deleteDataset(datasetId: string): Promise<{ deleted: boolean; dataset_id: string }> {
    return request(`/api/datasets/${encodeURIComponent(datasetId)}`, { method: 'DELETE' });
  },

  activateDataset(datasetId: string): Promise<DatasetSummary> {
    return request<DatasetSummary>(`/api/datasets/${encodeURIComponent(datasetId)}/activate`, {
      method: 'POST',
    });
  },

  getAnalysis(datasetId: string): Promise<AnalysisResult> {
    return request<AnalysisResult>(`/api/datasets/${encodeURIComponent(datasetId)}/analysis`);
  },

  getFeatures(datasetId: string, limit = 500): Promise<FeaturePreview> {
    return request<FeaturePreview>(
      `/api/datasets/${encodeURIComponent(datasetId)}/features?limit=${limit}`,
    );
  },

  async downloadDatasetCsv(datasetId: string): Promise<Blob> {
    let response: Response;
    try {
      response = await fetch(apiUrl(`/api/datasets/${encodeURIComponent(datasetId)}/export`));
    } catch {
      throw new ApiError('Cannot reach the Resistance Lab backend. Start the FastAPI server.', 0);
    }
    if (!response.ok) throw await parseError(response);
    return response.blob();
  },

  simulate(config: Record<string, unknown>): Promise<SimulateResponse> {
    return request<SimulateResponse>('/api/simulate', jsonRequest('POST', config));
  },

  trainModel(payload: TrainingPayload): Promise<ModelDetail> {
    return request<ModelDetail>('/api/models', jsonRequest('POST', payload));
  },

  async listModels(params?: { dataset_id?: string; purpose?: string }): Promise<ModelListResponse> {
    const query = new URLSearchParams();
    if (params?.dataset_id) query.set('dataset_id', params.dataset_id);
    if (params?.purpose) query.set('purpose', params.purpose);
    const suffix = query.toString() ? `?${query.toString()}` : '';
    return request<ModelListResponse>(`/api/models${suffix}`);
  },

  getModel(modelId: string): Promise<ModelSummary> {
    return request<ModelSummary>(`/api/models/${encodeURIComponent(modelId)}`);
  },

  getPredictions(modelId: string): Promise<HeldOutPredictionResponse> {
    return request<HeldOutPredictionResponse>(
      `/api/models/${encodeURIComponent(modelId)}/predictions`,
    );
  },

  predict(modelId: string, records: MeasurementInput[]): Promise<UnseenPredictionResponse> {
    return request<UnseenPredictionResponse>(
      `/api/models/${encodeURIComponent(modelId)}/predict`,
      jsonRequest('POST', { records }),
    );
  },

  async predictCsv(modelId: string, file: File): Promise<UnseenPredictionResponse> {
    const form = new FormData();
    form.append('file', file);
    return request<UnseenPredictionResponse>(
      `/api/models/${encodeURIComponent(modelId)}/predict-csv`,
      { method: 'POST', body: form },
    );
  },
};
