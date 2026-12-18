import { useEffect, useState } from 'react';
import { api } from '../api';
import { LineChart } from '../components/LineChart';
import { useWorkspace } from '../workspace';
import type { AnalysisResult } from '../types';
import { errorMessage, fmt, SEVERITY_COLORS, triggerDownload } from '../utils';

type ChartMetric =
  | 'mean_contact_voltage_v'
  | 'mean_current_a'
  | 'mean_estimated_contact_resistance_ohm';

export function AnalysisPage() {
  const workspace = useWorkspace();
  const activeId = workspace.activeDataset?.id ?? null;
  const appliedReference = workspace.settings?.reference_resistance_ohm ?? 0.05;
  const [analysis, setAnalysis] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [referenceInput, setReferenceInput] = useState(String(appliedReference));
  const [referenceError, setReferenceError] = useState<string | null>(null);
  const [applying, setApplying] = useState(false);
  const [exporting, setExporting] = useState(false);

  useEffect(() => {
    setReferenceInput(String(appliedReference));
  }, [appliedReference]);

  useEffect(() => {
    let cancelled = false;
    if (!activeId) {
      setAnalysis(null);
      return;
    }
    setLoading(true);
    api
      .getAnalysis(activeId)
      .then((result) => {
        if (!cancelled) setAnalysis(result);
      })
      .catch((err) => {
        if (!cancelled) {
          setAnalysis(null);
          workspace.notify(`Could not compute analysis: ${errorMessage(err)}`);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeId, appliedReference, workspace.revision, workspace.notify]);

  const applyReference = async () => {
    const value = Number(referenceInput);
    if (!Number.isFinite(value) || value <= 0) {
      setReferenceError('Reference resistance must be greater than zero.');
      return;
    }
    setReferenceError(null);
    setApplying(true);
    try {
      const response = await api.updateReferenceResistance(value);
      await workspace.refresh();
      workspace.notify(
        response.invalidated_models > 0
          ? `Reference resistance updated to ${response.reference_resistance_ohm} Ω; ${response.invalidated_models} model result(s) invalidated.`
          : `Reference resistance remains ${response.reference_resistance_ohm} Ω.`,
      );
    } catch (err) {
      setReferenceError(errorMessage(err));
      workspace.notify(`Could not update reference resistance: ${errorMessage(err)}`);
    } finally {
      setApplying(false);
    }
  };

  const exportCsv = async () => {
    if (!activeId) {
      workspace.notify('No computed records available to export.');
      return;
    }
    setExporting(true);
    try {
      const blob = await api.downloadDatasetCsv(activeId);
      triggerDownload(blob, 'resistance_lab_full_dataset.csv');
      workspace.notify('Exported the active dataset with derived electrical measurements.');
    } catch (err) {
      workspace.notify(`CSV export failed: ${errorMessage(err)}`);
    } finally {
      setExporting(false);
    }
  };

  const chartRows = analysis?.chart_rows ?? [];
  const pointsFor = (metric: ChartMetric) =>
    chartRows.map((row) => ({ load_ohms: row.load_ohms, severity: row.severity, value: row[metric] }));
  const derivedRows = (analysis?.derived_rows ?? []).filter((row) => row.valid);
  const total = analysis?.summary.total_records ?? 0;
  const invalid = analysis?.summary.invalid_records ?? 0;
  const hasValid = derivedRows.length > 0;

  let invalidText = 'Invalid measurements are excluded from calculations.';
  if (total > 0) {
    invalidText =
      invalid > 0
        ? `${invalid} of ${total} records excluded: nonphysical, missing, or non-finite measurements.`
        : `${total} records included; no invalid measurements detected.`;
  }

  return (
    <section className="page active" id="analysis">
      <div className="step">
        STEP 02 / 06 · DERIVED MEASUREMENTS <em>ANSWERS RQ1, RQ2</em>
      </div>
      <h1>Electrical analysis</h1>
      <p className="intro">
        Estimate contact resistance from imported voltage and current, then compare readings across
        severities and loads.
      </p>
      <div className="grid2 grid-analysis">
        <section className="card">
          <h2>Contact ΔV, current and estimated R</h2>
          <p className="sub">
            Computed from the active simulation dataset
            {activeId ? ` · R_ref = ${fmt(appliedReference, 4)} Ω` : ''}.
          </p>
          <div id="analysisLegend" className="legend">
            {(analysis?.severities ?? []).map((severity) => (
              <span key={severity}>
                <i style={{ background: SEVERITY_COLORS[severity] ?? '#2458d3' }} />
                {severity}
              </span>
            ))}
          </div>
          <div className="grid3">
            <div>
              <h3>Contact ΔV vs load (V)</h3>
              <LineChart points={pointsFor('mean_contact_voltage_v')} title="Mean contact voltage drop vs load" testId="voltageChart" />
            </div>
            <div>
              <h3>Current vs load (A)</h3>
              <LineChart points={pointsFor('mean_current_a')} title="Mean current vs load" testId="currentChart" />
            </div>
            <div>
              <h3>Estimated R by severity (Ω)</h3>
              <LineChart
                points={pointsFor('mean_estimated_contact_resistance_ohm')}
                title="Mean estimated contact resistance by severity"
                testId="resistanceChart"
              />
            </div>
          </div>
          <div id="analysisEmpty" className="empty" style={{ display: hasValid ? 'none' : 'block' }}>
            {loading
              ? 'Computing electrical analysis…'
              : activeId
                ? 'No valid derived readings available.'
                : 'Import simulation data to compute electrical analysis.'}
          </div>
        </section>

        <section className="card">
          <h2>Calculation methods</h2>
          <p className="sub">
            Computed from valid measurements. Estimated resistance = contact voltage drop / current
            (V/A = Ω). Load-normalized resistance = estimated resistance / load resistance (Ω/Ω).
            Resistance ratio = estimated resistance / R_ref (Ω/Ω). Contact power = current² ×
            estimated resistance (A²·Ω = W).
          </p>
          <div className="field">
            <label htmlFor="referenceResistance">Reference resistance R_ref (Ω)</label>
            <input
              id="referenceResistance"
              type="number"
              min="0.000001"
              step="0.001"
              value={referenceInput}
              onChange={(event) => setReferenceInput(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter') void applyReference();
              }}
            />
          </div>
          {referenceError && <p className="error-text">{referenceError}</p>}
          <div className="btnrow">
            <button
              type="button"
              className="btn primary"
              id="applyReference"
              disabled={applying}
              onClick={applyReference}
            >
              {applying ? 'Applying…' : 'Apply R_ref'}
            </button>
          </div>
          <p className="inline-note">
            Changing R_ref updates persisted settings and automatically invalidates models trained
            with the previous feature configuration.
          </p>
        </section>
      </div>

      <section className="card section">
        <div className="section-head">
          <div>
            <h2>Derived measurements</h2>
            <p className="sub">Calculated using imported contact voltage, current and load readings.</p>
            <p className="sub" id="invalidCount">
              {invalidText}
            </p>
          </div>
          <button
            type="button"
            className="btn"
            id="exportDerived"
            disabled={exporting || !activeId}
            onClick={exportCsv}
          >
            {exporting ? 'Exporting…' : 'Export full dataset (CSV)'}
          </button>
        </div>
        <div className="tablewrap">
          <table id="derivedTable">
            <thead>
              <tr>
                <th>Load resistance (Ω)</th>
                <th>Connection severity</th>
                <th>Contact voltage drop (V)</th>
                <th>Current (A)</th>
                <th>Estimated contact resistance (Ω)</th>
                <th>Load-normalized resistance (Ω/Ω)</th>
                <th>Resistance ratio (Ω/Ω)</th>
                <th>Contact power dissipation (W)</th>
              </tr>
            </thead>
            <tbody>
              {derivedRows.length === 0 ? (
                <tr>
                  <td className="empty" colSpan={8}>
                    No derived readings available.
                  </td>
                </tr>
              ) : (
                derivedRows.slice(0, 1000).map((row) => (
                  <tr key={row.row_index}>
                    <td>{fmt(row.load_ohms, 9)}</td>
                    <td>
                      <span className={`badge ${row.severity === 'Normal' ? 'normal' : 'fault'}`}>
                        {row.severity ?? '—'}
                      </span>
                    </td>
                    <td>{fmt(row.contact_voltage_v, 12)}</td>
                    <td>{fmt(row.current_a, 12)}</td>
                    <td>{fmt(row.estimated_contact_resistance_ohm, 15)}</td>
                    <td>{fmt(row.load_normalized_resistance, 15)}</td>
                    <td>{fmt(row.resistance_ratio, 15)}</td>
                    <td>{fmt(row.contact_power_w, 15)}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </section>
  );
}
