import { useCallback, useEffect, useRef, useState } from 'react';
import { AnalysisPage } from './pages/AnalysisPage';
import { DetectionPage } from './pages/DetectionPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { PilotPage } from './pages/PilotPage';
import { RequirementsPage } from './pages/RequirementsPage';
import { SimulationPage } from './pages/SimulationPage';
import { useWorkspace, WorkspaceProvider } from './workspace';

type PageId = 'simulation' | 'analysis' | 'detection' | 'evaluation' | 'pilot' | 'requirements';

const NAV_ITEMS: { id: PageId; icon: string; label: string; num: string; crumb: string }[] = [
  { id: 'simulation', icon: '⌁', label: 'Circuit simulation', num: '01', crumb: 'Circuit simulation' },
  { id: 'analysis', icon: '⌁', label: 'Electrical analysis', num: '02', crumb: 'Electrical analysis' },
  { id: 'detection', icon: '⊞', label: 'AI detection', num: '03', crumb: 'AI detection' },
  { id: 'evaluation', icon: '▦', label: 'Model evaluation', num: '04', crumb: 'Model evaluation' },
  { id: 'pilot', icon: '⑂', label: 'Decision Tree Pilot', num: '05', crumb: 'Decision Tree Pilot' },
  { id: 'requirements', icon: '▤', label: 'Requirements map', num: '06', crumb: 'Requirements map' },
];

function WorkspaceLayout({ notify }: { notify: (message: string) => void }) {
  const [page, setPage] = useState<PageId>('simulation');
  const { error, refresh } = useWorkspace();
  const active = NAV_ITEMS.find((item) => item.id === page) ?? NAV_ITEMS[0];

  return (
    <>
      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark">ϟ</div>
          <div>
            <strong>Resistance Lab</strong>
            <small>Research workspace</small>
          </div>
        </div>
        <div className="navcaption">RESEARCH WORKFLOW</div>
        <nav className="nav" aria-label="Research workflow">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={page === item.id ? 'active' : undefined}
              data-page={item.id}
              aria-current={page === item.id ? 'page' : undefined}
              onClick={() => setPage(item.id)}
            >
              <span className="icon" aria-hidden="true">
                {item.icon}
              </span>
              <span>{item.label}</span>
              <span className="num">{item.num}</span>
            </button>
          ))}
        </nav>
        <div className="project">
          <b>ACADEMIC PROJECT</b>
          Development of an AI-Based System for Early Detection of Loose Electrical Connections
          Using Resistance Analysis
        </div>
      </aside>
      <main className="main">
        <header className="topbar">
          <div className="crumb">
            Research workspace　›　<strong id="crumb">{active.crumb}</strong>
          </div>
          <div className="simonly">♙　Simulation only</div>
        </header>
        <div className="content">
          {error && (
            <div className="stale-alert" role="alert">
              <strong>Backend unavailable.</strong> {error}{' '}
              <button
                type="button"
                className="btn"
                onClick={() => {
                  refresh().catch(() => undefined);
                }}
              >
                Retry
              </button>
            </div>
          )}
          {page === 'simulation' && <SimulationPage />}
          {page === 'analysis' && <AnalysisPage />}
          {page === 'detection' && <DetectionPage />}
          {page === 'evaluation' && <EvaluationPage />}
          {page === 'pilot' && <PilotPage />}
          {page === 'requirements' && <RequirementsPage />}
        </div>
      </main>
    </>
  );
}

export default function App() {
  const [toast, setToast] = useState<string | null>(null);
  const toastTimer = useRef<number | null>(null);

  const notify = useCallback((message: string) => {
    setToast(message);
    if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 4400);
  }, []);

  useEffect(
    () => () => {
      if (toastTimer.current !== null) window.clearTimeout(toastTimer.current);
    },
    [],
  );

  return (
    <WorkspaceProvider notify={notify}>
      <WorkspaceLayout notify={notify} />
      <div id="toast" className={toast ? 'toast show' : 'toast'} role="status" aria-live="polite">
        {toast}
      </div>
    </WorkspaceProvider>
  );
}
