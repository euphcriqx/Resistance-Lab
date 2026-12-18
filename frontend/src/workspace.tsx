import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { api } from './api';
import type { DatasetSummary, Health, ModelSummary, Settings } from './types';
import { errorMessage } from './utils';

interface WorkspaceContextValue {
  health: Health | null;
  settings: Settings | null;
  datasets: DatasetSummary[];
  activeDataset: DatasetSummary | null;
  models: ModelSummary[];
  revision: number;
  ready: boolean;
  error: string | null;
  refresh: () => Promise<void>;
  activateDataset: (datasetId: string) => Promise<void>;
  notify: (message: string) => void;
}

const WorkspaceContext = createContext<WorkspaceContextValue | null>(null);

export function WorkspaceProvider({
  children,
  notify,
}: {
  children: ReactNode;
  notify: (message: string) => void;
}) {
  const [health, setHealth] = useState<Health | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [datasets, setDatasets] = useState<DatasetSummary[]>([]);
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [revision, setRevision] = useState(0);
  const [ready, setReady] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [datasetList, currentSettings, currentHealth] = await Promise.all([
        api.listDatasets(),
        api.getSettings(),
        api.getHealth(),
      ]);
      setDatasets(datasetList.datasets);
      setSettings(currentSettings);
      setHealth(currentHealth);
      const activeId = currentSettings.active_dataset_id;
      const modelList = activeId
        ? await api.listModels({ dataset_id: activeId })
        : { models: [] as ModelSummary[] };
      setModels(modelList.models);
      setError(null);
      setReady(true);
      setRevision((value) => value + 1);
    } catch (err) {
      setError(errorMessage(err));
      setReady(true);
      throw err;
    }
  }, []);

  useEffect(() => {
    refresh().catch(() => undefined);
  }, [refresh]);

  const activateDataset = useCallback(
    async (datasetId: string) => {
      await api.activateDataset(datasetId);
      await refresh();
    },
    [refresh],
  );

  const activeDataset = useMemo(
    () => datasets.find((dataset) => dataset.id === settings?.active_dataset_id) ?? null,
    [datasets, settings?.active_dataset_id],
  );

  const value = useMemo<WorkspaceContextValue>(
    () => ({
      health,
      settings,
      datasets,
      activeDataset,
      models,
      revision,
      ready,
      error,
      refresh,
      activateDataset,
      notify,
    }),
    [health, settings, datasets, activeDataset, models, revision, ready, error, refresh, activateDataset, notify],
  );

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}

export function useWorkspace(): WorkspaceContextValue {
  const value = useContext(WorkspaceContext);
  if (!value) throw new Error('useWorkspace must be used inside WorkspaceProvider.');
  return value;
}
