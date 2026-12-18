import { useEffect, useRef, useState } from 'react';
import { api } from '../api';
import { useWorkspace } from '../workspace';
import type { DatasetDetail } from '../types';
import { errorMessage, findRangeOverlaps, fmt } from '../utils';

interface SimulationConfig {
  voltage: string;
  circuitType: string;
  normalRange: string;
  earlyRange: string;
  moderateRange: string;
  severeRange: string;
  voltageNoise: string;
  currentNoise: string;
  runs: string;
  loads: string;
}

const DEFAULT_CONFIG: SimulationConfig = {
  voltage: '12',
  circuitType: 'DC series',
  normalRange: '0.035-0.090',
  earlyRange: '0.075-0.160',
  moderateRange: '0.160-0.350',
  severeRange: '0.350-0.600',
  voltageNoise: '2',
  currentNoise: '2',
  runs: '20',
  loads: '6, 9, 12, 18, 24',
};

export function SimulationPage() {
  const workspace = useWorkspace();
  const [config, setConfig] = useState<SimulationConfig>(DEFAULT_CONFIG);
  const [detail, setDetail] = useState<DatasetDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [importing, setImporting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const activeId = workspace.activeDataset?.id ?? null;

  useEffect(() => {
    let cancelled = false;
    if (!activeId) {
      setDetail(null);
      return;
    }
    setDetailLoading(true);
    api
      .getDataset(activeId, 1000)
      .then((result) => {
        if (!cancelled) setDetail(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setDetail(null);
          workspace.notify(`Could not load dataset: ${errorMessage(err)}`);
        }
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeId, workspace.revision, workspace.notify]);

  const update = (field: keyof SimulationConfig, value: string) =>
    setConfig((previous) => ({ ...previous, [field]: value }));

  const overlaps = findRangeOverlaps([
    { name: 'Normal', text: config.normalRange },
    { name: 'Early loose', text: config.earlyRange },
    { name: 'Moderate loose', text: config.moderateRange },
    { name: 'Severe loose', text: config.severeRange },
  ]);

  const runSimulation = async () => {
    setRunning(true);
    try {
      const payload = {
        source_voltage_v: Number(config.voltage),
        circuit_type: config.circuitType,
        ranges: {
          normal: config.normalRange,
          early_loose: config.earlyRange,
          moderate_loose: config.moderateRange,
          severe_loose: config.severeRange,
        },
        voltage_noise_mv: Number(config.voltageNoise),
        current_noise_ma: Number(config.currentNoise),
        repeated_runs: Number(config.runs),
        load_resistances_ohms: config.loads.split(',').map((part) => Number(part.trim())),
      };
      await api.simulate(payload);
      await workspace.refresh();
      workspace.notify('ngspice simulation completed.');
    } catch (err) {
      workspace.notify(`Simulation unavailable: ${errorMessage(err)}`);
    } finally {
      setRunning(false);
    }
  };

  const importFile = async (file: File | undefined) => {
    if (!file) return;
    setImporting(true);
    try {
      await api.importDataset(file, file.name);
      await workspace.refresh();
      workspace.notify(`Imported and validated simulation dataset "${file.name}".`);
    } catch (err) {
      workspace.notify(`CSV import failed: ${errorMessage(err)}`);
    } finally {
      setImporting(false);
    }
  };

  const resetConfiguration = () => {
    setConfig(DEFAULT_CONFIG);
    workspace.notify('Configuration reset. Stored datasets remain available.');
  };

  const rows = detail?.rows ?? [];
  const loadCount = new Set(rows.map((row) => row.load_ohms)).size;
  const classCount = new Set(rows.map((row) => row.severity).filter(Boolean)).size;
  const summaryDataset = detail ?? workspace.activeDataset;
  const simStateText = activeId
    ? detailLoading
      ? 'Loading active dataset…'
      : summaryDataset
        ? `${summaryDataset.row_count.toLocaleString()} records loaded from ${summaryDataset.source}.`
        : 'No simulation dataset loaded.'
    : 'No simulation dataset loaded.';

  return (
    <section className="page active" id="simulation">
      <div className="step">
        STEP 01 / 06 · SETUP &amp; SIMULATED DATA <em>RESEARCH WORKFLOW</em>
      </div>
      <h1>Circuit simulation</h1>
      <p className="intro">
        Configure a resistive circuit and compare connection severity across a five-load sweep.
      </p>
      <div className="grid2">
        <section className="card">
          <h2>Circuit configuration</h2>
          <p className="sub">Editable inputs for a reproducible four-severity, five-load sweep.</p>
          <div className="formgrid">
            <div className="field">
              <label htmlFor="voltage">Source voltage (V)</label>
              <input
                id="voltage"
                type="number"
                min="0.1"
                step="0.1"
                value={config.voltage}
                onChange={(event) => update('voltage', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="circuitType">Circuit type</label>
              <select
                id="circuitType"
                value={config.circuitType}
                onChange={(event) => update('circuitType', event.target.value)}
              >
                <option>DC series</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="normalRange">Normal range (Ω)</label>
              <input
                id="normalRange"
                value={config.normalRange}
                onChange={(event) => update('normalRange', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="earlyRange">Early loose range (Ω)</label>
              <input
                id="earlyRange"
                value={config.earlyRange}
                onChange={(event) => update('earlyRange', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="moderateRange">Moderate loose range (Ω)</label>
              <input
                id="moderateRange"
                value={config.moderateRange}
                onChange={(event) => update('moderateRange', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="severeRange">Severe loose range (Ω)</label>
              <input
                id="severeRange"
                value={config.severeRange}
                onChange={(event) => update('severeRange', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="voltageNoise">Voltage noise (mV)</label>
              <input
                id="voltageNoise"
                type="number"
                min="0"
                step="0.1"
                value={config.voltageNoise}
                onChange={(event) => update('voltageNoise', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="currentNoise">Current noise (mA)</label>
              <input
                id="currentNoise"
                type="number"
                min="0"
                step="0.1"
                value={config.currentNoise}
                onChange={(event) => update('currentNoise', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="runs">Repeated runs (seeds)</label>
              <input
                id="runs"
                type="number"
                min="1"
                max="1000"
                step="1"
                value={config.runs}
                onChange={(event) => update('runs', event.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="loads">Load resistance sweep (Ω)</label>
              <input
                id="loads"
                value={config.loads}
                onChange={(event) => update('loads', event.target.value)}
              />
            </div>
          </div>
          {overlaps.length > 0 && (
            <div className="alert" id="overlapWarning">
              Research ranges overlap: {overlaps.join(' ')} The configured ranges are preserved.
            </div>
          )}
          <div className="btnrow">
            <button
              type="button"
              className="btn primary"
              id="runSimulation"
              disabled={running}
              onClick={runSimulation}
            >
              {running ? 'Checking simulation backend…' : 'Run ngspice simulation'}
            </button>
            <button
              type="button"
              className="btn"
              id="importBtn"
              disabled={importing}
              onClick={() => fileInputRef.current?.click()}
            >
              {importing ? 'Importing…' : 'Load saved ngspice results'}
            </button>
            <input
              ref={fileInputRef}
              id="fileInput"
              type="file"
              accept=".csv,text/csv"
              hidden
              onChange={(event) => {
                const file = event.target.files?.[0];
                void importFile(file);
                event.target.value = '';
              }}
            />
            <button type="button" className="btn" id="reset" onClick={resetConfiguration}>
              Reset
            </button>
          </div>
          <p className="sub" id="simState" style={{ margin: '9px 0 0' }}>
            {simStateText}
          </p>
        </section>

        <section className="card">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <h2>DC series circuit</h2>
              <p className="sub">Contact voltage drop is measured across the modeled connection.</p>
            </div>
            <span className="badge unknown">RESISTIVE MODEL</span>
          </div>
          <div className="circuit">
            <svg
              viewBox="0 0 680 220"
              role="img"
              aria-label="DC series circuit with source contact resistor and load"
            >
              <g fill="none" stroke="#7791b7" strokeWidth="2.5">
                <path d="M120 55H255m150 0h135v105H120V55" />
                <path d="M135 100v-24m0 48v-24" />
                <path d="M260 55l10-12 13 24 13-24 13 24 13-24 13 24 13-12" />
                <path d="M510 72h20v68h-20z" />
                <path d="M260 25v30m146-30v30M260 25h146" strokeDasharray="5 4" />
              </g>
              <circle cx="135" cy="112" r="26" fill="white" stroke="#7791b7" strokeWidth="2" />
              <text x="127" y="108" fill="#536c91" fontSize="17">
                +
              </text>
              <text x="128" y="124" fill="#536c91" fontSize="17">
                −
              </text>
              <text x="274" y="17" fill="#2458d3" fontSize="12">
                ΔV across contact
              </text>
              <text x="290" y="82" fill="#2458d3" fontSize="12">
                R contact
              </text>
              <text x="490" y="161" fill="#536c91" fontSize="12">
                R load
              </text>
              <text x="72" y="190" fill="#536c91" fontSize="12" id="diagramVoltage">
                {Number(config.voltage) || config.voltage} V DC
              </text>
              <text x="315" y="166" fill="#536c91" fontSize="13">
                I →
              </text>
            </svg>
          </div>
          <div className="statusline">
            <span className="method">METHOD</span>
            <span id="simulationMethod">
              {workspace.health?.ngspice_available
                ? 'ngspice backend available · ideal DC series circuit with seeded measurement noise'
                : 'Ideal DC series circuit · no physical measurements · ngspice executable not found on server PATH; no substitute data is generated'}
            </span>
          </div>
        </section>
      </div>

      <section className="card section">
        <div className="section-head">
          <div>
            <h2>Simulation dataset</h2>
            <p className="sub">
              Rows appear only after importing validated simulation results or connecting a working
              ngspice backend. The active dataset is persisted in SQLite.
            </p>
          </div>
          {workspace.datasets.length > 0 && (
            <div className="field" style={{ minWidth: 230 }}>
              <label htmlFor="simDatasetSelect">Active dataset</label>
              <select
                id="simDatasetSelect"
                value={workspace.activeDataset?.id ?? ''}
                onChange={(event) => {
                  if (event.target.value) {
                    workspace.activateDataset(event.target.value).catch((err) => {
                      workspace.notify(`Could not activate dataset: ${errorMessage(err)}`);
                    });
                  }
                }}
              >
                {workspace.datasets.map((dataset) => (
                  <option key={dataset.id} value={dataset.id}>
                    {dataset.name} · {dataset.row_count} records
                  </option>
                ))}
              </select>
            </div>
          )}
        </div>
        <div id="simSummary" className="metrics">
          {summaryDataset && (
            <>
              <div className="metric">
                <small>Imported records</small>
                <strong>{summaryDataset.row_count.toLocaleString()}</strong>
              </div>
              <div className="metric">
                <small>Load values</small>
                <strong>{loadCount || '—'}</strong>
              </div>
              <div className="metric">
                <small>Severity classes</small>
                <strong>{classCount || '—'}</strong>
              </div>
              <div className="metric">
                <small>Source</small>
                <strong style={{ fontSize: 13 }}>{summaryDataset.source}</strong>
              </div>
            </>
          )}
        </div>
        <div className="tablewrap" style={{ marginTop: 10 }}>
          <table id="simTable">
            <thead>
              <tr>
                <th>Run ID</th>
                <th>Severity</th>
                <th>Actual R (Ω)</th>
                <th>Load (Ω)</th>
                <th>Ideal ΔV (V)</th>
                <th>Measured ΔV (V)</th>
                <th>Ideal I (A)</th>
                <th>Measured I (A)</th>
                <th>Voltage noise (mV)</th>
                <th>Current noise (mA)</th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 ? (
                <tr>
                  <td className="empty" colSpan={10}>
                    No simulation results. Import an ngspice CSV to begin.
                  </td>
                </tr>
              ) : (
                rows.map((row) => (
                  <tr key={row.id}>
                    <td>{row.simulation_run_id}</td>
                    <td>
                      <span className={`badge ${row.severity === 'Normal' ? 'normal' : 'fault'}`}>
                        {row.severity ?? '—'}
                      </span>
                    </td>
                    <td>{fmt(row.contact_resistance_ohms, 6)}</td>
                    <td>{fmt(row.load_ohms, 3)}</td>
                    <td>{fmt(row.ideal_contact_voltage_v, 6)}</td>
                    <td>{fmt(row.contact_voltage_v, 6)}</td>
                    <td>{fmt(row.ideal_current_a, 6)}</td>
                    <td>{fmt(row.current_a, 6)}</td>
                    <td>{fmt(row.voltage_noise_mv, 3)}</td>
                    <td>{fmt(row.current_noise_ma, 3)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        {detail && detail.row_count > detail.returned_rows && (
          <p className="inline-note">
            Showing the first {detail.returned_rows.toLocaleString()} of{' '}
            {detail.row_count.toLocaleString()} records. Training and evaluation use all valid
            persisted records.
          </p>
        )}
      </section>
    </section>
  );
}
