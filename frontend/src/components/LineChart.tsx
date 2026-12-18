import { useId } from 'react';
import { fmt, SEVERITY_COLORS, SEVERITIES } from '../utils';

export interface LinePoint {
  load_ohms: number;
  severity: string;
  value: number;
}

interface LineChartProps {
  points: LinePoint[];
  title: string;
  yLabel?: string;
  testId?: string;
}

export function LineChart({ points, title, testId }: LineChartProps) {
  const gradientId = useId().replace(/:/g, '');
  const width = 300;
  const height = 170;
  const left = 40;
  const right = 9;
  const top = 10;
  const bottom = 26;
  const plotWidth = width - left - right;
  const plotHeight = height - top - bottom;

  if (!points.length) {
    return (
      <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title}: no data`}>
        <text x={width / 2} y={height / 2} textAnchor="middle">
          No valid data
        </text>
      </svg>
    );
  }

  const loads = [...new Set(points.map((point) => point.load_ohms))].sort((a, b) => a - b);
  const severities = [...new Set(points.map((point) => point.severity))].sort((a, b) => {
    const leftIndex = SEVERITIES.indexOf(a);
    const rightIndex = SEVERITIES.indexOf(b);
    if (leftIndex >= 0 && rightIndex >= 0) return leftIndex - rightIndex;
    if (leftIndex >= 0) return -1;
    if (rightIndex >= 0) return 1;
    return a.localeCompare(b);
  });
  const values = points.map((point) => point.value).filter(Number.isFinite);
  const maxValue = Math.max(...values, 0) * 1.12 || 1;
  const xFor = (load: number) => {
    if (loads.length === 1) return left + plotWidth / 2;
    const index = loads.indexOf(load);
    return left + (plotWidth * index) / (loads.length - 1);
  };

  return (
    <svg
      className="chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={title}
      data-testid={testId}
    >
      <title>{title}</title>
      <defs>
        <linearGradient id={gradientId} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0%" stopColor="#edf3fb" />
          <stop offset="100%" stopColor="#f7faff" />
        </linearGradient>
      </defs>
      <rect x={left} y={top} width={plotWidth} height={plotHeight} fill={`url(#${gradientId})`} opacity="0.55" />
      {[0, 1, 2, 3].map((step) => {
        const y = top + (plotHeight * step) / 3;
        const label = maxValue * (1 - step / 3);
        return (
          <g key={step}>
            <line x1={left} y1={y} x2={width - right} y2={y} stroke="#e5ebf3" />
            <text x={left - 5} y={y + 3} textAnchor="end">
              {fmt(label, 2)}
            </text>
          </g>
        );
      })}
      {loads.map((load) => (
        <text key={load} x={xFor(load)} y={height - 6} textAnchor="middle">
          {fmt(load, 0)}
        </text>
      ))}
      {severities.map((severity) => {
        const color = SEVERITY_COLORS[severity] ?? '#2458d3';
        const series = points
          .filter((point) => point.severity === severity && Number.isFinite(point.value))
          .sort((a, b) => a.load_ohms - b.load_ohms);
        const coordinates = series.map((point) => {
          const x = xFor(point.load_ohms);
          const y = top + plotHeight * (1 - point.value / maxValue);
          return `${x.toFixed(3)},${y.toFixed(3)}`;
        });
        return (
          <g key={severity} data-series={severity}>
            {coordinates.length > 1 && (
              <polyline
                fill="none"
                stroke={color}
                strokeWidth="2"
                points={coordinates.join(' ')}
                data-testid={`line-${severity}`}
              />
            )}
            {series.map((point) => {
              const x = xFor(point.load_ohms);
              const y = top + plotHeight * (1 - point.value / maxValue);
              return (
                <circle key={point.load_ohms} cx={x} cy={y} r="2.4" fill={color}>
                  <title>{`${severity} · ${fmt(point.load_ohms, 1)} Ω · ${fmt(point.value, 6)}`}</title>
                </circle>
              );
            })}
          </g>
        );
      })}
    </svg>
  );
}
