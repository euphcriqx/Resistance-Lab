import { useCallback, useEffect, useRef, useState } from 'react';
import { AnalysisPage } from './pages/AnalysisPage';
import { DetectionPage } from './pages/DetectionPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { PilotPage } from './pages/PilotPage';
import { RequirementsPage } from './pages/RequirementsPage';
import { SimulationPage } from './pages/SimulationPage';
import { applyTheme, resolveTheme, type Theme } from './theme';
import { useWorkspace, WorkspaceProvider } from './workspace';

type PageId = 'simulation' | 'analysis' | 'detection' | 'evaluation' | 'pilot' | 'requirements';

const NAV_ITEMS: { id: PageId; icon: string; label: string; num: string; crumb: string }[] = [
  { id: 'simulation', icon: 'circuit', label: 'Circuit simulation', num: '01', crumb: 'Circuit simulation' },
  { id: 'analysis', icon: 'chart', label: 'Electrical analysis', num: '02', crumb: 'Electrical analysis' },
  { id: 'detection', icon: 'cpu', label: 'AI detection', num: '03', crumb: 'AI detection' },
  { id: 'evaluation', icon: 'evaluate', label: 'Model evaluation', num: '04', crumb: 'Model evaluation' },
  { id: 'pilot', icon: 'tree', label: 'Decision Tree Pilot', num: '05', crumb: 'Decision Tree Pilot' },
  { id: 'requirements', icon: 'clipboard', label: 'Requirements map', num: '06', crumb: 'Requirements map' },
];

/* Stroke icon set — 24px grid, inherits currentColor. */
const ICONS: Record<string, React.ReactNode> = {
  circuit: (
    <>
      <path d="M3 12h3l1.7-4.7L11 16.7l2.7-8.9L15.4 12H21" />
    </>
  ),
  chart: (
    <>
      <path d="M4 4v16h16" />
      <path d="M7.5 15.2l3.6-4.4 3 2.6 4.4-6" />
      <circle cx="7.5" cy="15.2" r="1.15" fill="currentColor" stroke="none" />
    </>
  ),
  cpu: (
    <>
      <rect x="7" y="7" width="10" height="10" rx="2.2" />
      <path d="M10 2.5v3M14 2.5v3M10 18.5v3M14 18.5v3M2.5 10h3M2.5 14h3M18.5 10h3M18.5 14h3" />
    </>
  ),
  evaluate: (
    <>
      <rect x="4" y="4" width="16" height="16" rx="3.2" />
      <path d="M8.4 12.3l2.5 2.5 4.7-5.2" />
    </>
  ),
  tree: (
    <>
      <circle cx="12" cy="5" r="2.2" />
      <circle cx="6" cy="19" r="2.2" />
      <circle cx="18" cy="19" r="2.2" />
      <path d="M12 7.2v3.1M12 10.3H6.7a.9.9 0 0 0-.9.9v5.6M12 10.3h5.3a.9.9 0 0 1 .9.9v5.6" />
    </>
  ),
  clipboard: (
    <>
      <path d="M9 4.2h6v3H9z" />
      <path d="M15 5.7h1.9A1.6 1.6 0 0 1 18.5 7.3v11.9a1.6 1.6 0 0 1-1.6 1.6H7.1a1.6 1.6 0 0 1-1.6-1.6V7.3a1.6 1.6 0 0 1 1.6-1.6H9" />
      <path d="M8.7 13.1l2.1 2.1 4.4-4.7" />
    </>
  ),
};

const sunIcon = (
  <>
    <circle cx="12" cy="12" r="4" />
    <path d="M12 2.4v2.2M12 19.4v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.4 12h2.2M19.4 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6" />
  </>
);

const moonIcon = <path d="M21 12.9A8.6 8.6 0 1 1 11.1 3 6.7 6.7 0 0 0 21 12.9z" />;

function NavIcon({ name }: { name: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.7"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {ICONS[name]}
    </svg>
  );
}

function WorkspaceLayout({
  theme,
  onToggleTheme,
}: {
  theme: Theme;
  onToggleTheme: () => void;
}) {
  const [page, setPage] = useState<PageId>('simulation');
  const { error, refresh } = useWorkspace();
  const active = NAV_ITEMS.find((item) => item.id === page) ?? NAV_ITEMS[0];
  const nextTheme: Theme = theme === 'dark' ? 'light' : 'dark';
  const themeLabel = `Switch to ${nextTheme} theme`;

  return (
    <>
      <aside className="sidebar">
        <div className="brand">
          <div className="brandmark" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="currentColor" focusable="false">
              <path d="M13.4 2 4.8 13.6h5.7L9.2 22l9.4-12.2h-5.9L13.4 2z" />
            </svg>
          </div>
          <div className="brand-text">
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
              aria-label={item.label}
              title={item.label}
              onClick={() => setPage(item.id)}
            >
              <span className="icon">
                <NavIcon name={item.icon} />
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
            <span>Research workspace</span>
            <span className="sep">›</span>
            <strong id="crumb">{active.crumb}</strong>
          </div>
          <div className="topbar-actions">
            <span className="status-pill">
              <i aria-hidden="true" />
              Simulation only
            </span>
            <button
              type="button"
              className="icon-btn theme-toggle"
              onClick={onToggleTheme}
              aria-label={themeLabel}
              title={themeLabel}
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                focusable="false"
              >
                {theme === 'dark' ? sunIcon : moonIcon}
              </svg>
            </button>
          </div>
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
  const [theme, setTheme] = useState<Theme>(() => resolveTheme());
  const toastTimer = useRef<number | null>(null);

  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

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

  const toggleTheme = () => setTheme((current) => (current === 'dark' ? 'light' : 'dark'));

  return (
    <WorkspaceProvider notify={notify}>
      <div className="app">
        <WorkspaceLayout theme={theme} onToggleTheme={toggleTheme} />
      </div>
      <div id="toast" className={toast ? 'toast show' : 'toast'} role="status" aria-live="polite">
        {toast}
      </div>
    </WorkspaceProvider>
  );
}
