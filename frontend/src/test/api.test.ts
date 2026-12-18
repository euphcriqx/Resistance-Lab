import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from '../api';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('API client', () => {
  it('sends JSON requests and returns parsed data', async () => {
    const fetchMock = vi.fn(async () =>
      jsonResponse({ reference_resistance_ohm: 0.06, invalidated_models: 2 }),
    );
    vi.stubGlobal('fetch', fetchMock);
    const result = await api.updateReferenceResistance(0.06);
    expect(result.invalidated_models).toBe(2);
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/settings/reference-resistance',
      expect.objectContaining({
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ value: 0.06 }),
      }),
    );
  });

  it('uploads datasets with multipart form data including optional name', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ id: 'ds-1', name: 'Run 1' }, 201));
    vi.stubGlobal('fetch', fetchMock);
    const file = new File(['load_ohms,contact_voltage_v,current_a\n1,1,1\n'], 'run.csv', {
      type: 'text/csv',
    });
    const result = await api.importDataset(file, 'Run 1');
    expect(result.id).toBe('ds-1');
    const [url, options] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/datasets/import');
    expect(options.method).toBe('POST');
    const form = options.body as FormData;
    expect(form.get('name')).toBe('Run 1');
    expect((form.get('file') as File).name).toBe('run.csv');
  });

  it('builds query strings for model listing', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ models: [] }));
    vi.stubGlobal('fetch', fetchMock);
    await api.listModels({ dataset_id: 'ds 1', purpose: 'pilot' });
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/models?dataset_id=ds+1&purpose=pilot',
      undefined,
    );
  });

  it('parses structured API errors including validation detail arrays', async () => {
    const detail = [
      { loc: ['body', 'test_percent'], msg: 'Input should be less than or equal to 50' },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ detail, errors: { code: 'validation' } }, 422)),
    );
    await expect(api.trainModel({ dataset_id: 'ds-1', test_percent: 90 })).rejects.toMatchObject({
      name: 'ApiError',
      status: 422,
      message: 'test_percent: Input should be less than or equal to 50',
      details: { code: 'validation' },
    });

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ detail: 'Model results invalidated.' }, 409)),
    );
    try {
      await api.getPredictions('model-1');
      throw new Error('Expected rejection');
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      expect((error as ApiError).status).toBe(409);
      expect((error as ApiError).message).toBe('Model results invalidated.');
    }
  });

  it('handles plain-text and network errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('plain failure', { status: 500 })),
    );
    await expect(api.getHealth()).rejects.toMatchObject({
      status: 500,
      message: 'plain failure',
    });

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch');
      }),
    );
    await expect(api.listDatasets()).rejects.toMatchObject({
      status: 0,
      message: 'Cannot reach the Resistance Lab backend. Start the FastAPI server.',
    });
  });

  it('downloads dataset CSV blobs and surfaces download errors', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('simulation_run_id\nS001\n', { status: 200 })),
    );
    const blob = await api.downloadDatasetCsv('ds-1');
    expect(await blob.text()).toContain('simulation_run_id');
    expect(fetch).toHaveBeenCalledWith('/api/datasets/ds-1/export');

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => jsonResponse({ detail: 'Dataset not found.' }, 404)),
    );
    await expect(api.downloadDatasetCsv('missing')).rejects.toMatchObject({
      status: 404,
      message: 'Dataset not found.',
    });
  });

  it('uploads unseen CSV to the prediction endpoint', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ count: 1, predictions: [] }));
    vi.stubGlobal('fetch', fetchMock);
    const file = new File(['load_ohms,contact_voltage_v,current_a\n12,1,1\n'], 'unseen.csv', {
      type: 'text/csv',
    });
    await api.predictCsv('model-9', file);
    const [url, options] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/models/model-9/predict-csv');
    expect(options.method).toBe('POST');
    expect((options.body as FormData).get('file')).toBeInstanceOf(File);
  });

  it('loads dataset detail with pagination query', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ id: 'ds-1', rows: [] }));
    vi.stubGlobal('fetch', fetchMock);
    await api.getDataset('ds-1', 10);
    expect(fetchMock).toHaveBeenCalledWith('/api/datasets/ds-1?limit=10', undefined);
  });
});
