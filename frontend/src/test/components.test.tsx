import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { ConfusionMatrix } from '../components/ConfusionMatrix';
import { Disclaimer } from '../components/Disclaimer';
import { ImportanceChart } from '../components/ImportanceChart';
import { LineChart } from '../components/LineChart';
import { MetricCards } from '../components/MetricCards';
import { TreeView } from '../components/TreeView';
import type { DecisionTreeExport, FeatureImportance, ModelMetrics, TreeNode } from '../types';

const metrics: ModelMetrics = {
  accuracy: 0.95,
  precision: 0.9,
  recall: 0.975,
  f1: 0.936,
  support: 60,
};

function makeTree(): DecisionTreeExport {
  const left: TreeNode = {
    id: 1,
    feature_index: null,
    feature: null,
    feature_label: null,
    threshold: null,
    impurity: 0,
    samples: 40,
    counts: [38, 2],
    value: [38, 2],
    predicted_class: 0,
    predicted_label: 'Normal',
    left: null,
    right: null,
  };
  const right: TreeNode = {
    ...left,
    id: 2,
    samples: 100,
    counts: [3, 97],
    value: [3, 97],
    predicted_class: 1,
    predicted_label: 'Faulty / Loose',
  };
  const root: TreeNode = {
    id: 0,
    feature_index: 0,
    feature: 'contact_voltage_v',
    feature_label: 'Contact voltage drop (V)',
    threshold: 0.1234,
    impurity: 0.4,
    samples: 140,
    counts: [41, 99],
    value: [41, 99],
    predicted_class: 1,
    predicted_label: 'Faulty / Loose',
    left,
    right,
  };
  return { node_count: 3, max_depth: 1, leaf_count: 2, class_weighted: false, root };
}

describe('metric and evaluation components', () => {
  it('renders all four metric cards with percentages', () => {
    const { container } = render(<MetricCards metrics={metrics} id="metricCards" />);
    expect(screen.getByText('95.0%')).toBeInTheDocument();
    expect(screen.getByText('90.0%')).toBeInTheDocument();
    expect(screen.getByText('97.5%')).toBeInTheDocument();
    expect(screen.getByText('93.6%')).toBeInTheDocument();
    expect(container.querySelector('#metricCards')).toBeInTheDocument();
    expect(screen.getByText('Accuracy')).toBeInTheDocument();
  });

  it('renders an empty metrics container when no metrics exist', () => {
    const { container } = render(<MetricCards metrics={null} />);
    expect(container.querySelector('.metrics')).toBeInTheDocument();
    expect(screen.queryByText('Accuracy')).not.toBeInTheDocument();
  });

  it('renders a standard confusion matrix', () => {
    const { container } = render(
      <ConfusionMatrix matrix={{ tn: 12, fp: 3, fn: 2, tp: 43 }} id="cm" />,
    );
    expect(container.querySelector('#cm')).toBeInTheDocument();
    expect(container.querySelector('[data-cell="tn"]')).toHaveTextContent('12');
    expect(container.querySelector('[data-cell="fp"]')).toHaveTextContent('3');
    expect(container.querySelector('[data-cell="fn"]')).toHaveTextContent('2');
    expect(container.querySelector('[data-cell="tp"]')).toHaveTextContent('43');
    expect(screen.getByLabelText('Confusion matrix')).toBeInTheDocument();
  });

  it('renders an empty state for a missing confusion matrix', () => {
    render(<ConfusionMatrix matrix={null} />);
    expect(screen.getByText(/Confusion matrix will appear/)).toBeInTheDocument();
  });
});

describe('charts and tree visualization', () => {
  it('renders dynamic series lines per severity with accessible titles', () => {
    render(
      <LineChart
        title="Contact voltage"
        testId="voltage-chart"
        points={[
          { load_ohms: 6, severity: 'Normal', value: 0.2 },
          { load_ohms: 12, severity: 'Normal', value: 0.3 },
          { load_ohms: 6, severity: 'Early loose', value: 0.4 },
          { load_ohms: 12, severity: 'Early loose', value: 0.55 },
        ]}
      />,
    );
    expect(screen.getByTestId('voltage-chart')).toBeInTheDocument();
    const normal = screen.getByTestId('line-Normal');
    expect(normal.getAttribute('stroke')).toBe('#16837b');
    expect(normal.getAttribute('points')?.split(' ')).toHaveLength(2);
    const early = screen.getByTestId('line-Early loose');
    expect(early.getAttribute('stroke')).toBe('#d49400');
    expect(screen.getByRole('img', { name: 'Contact voltage' })).toBeInTheDocument();
  });

  it('handles a single load and empty data', () => {
    const { rerender } = render(
      <LineChart
        title="Single"
        points={[{ load_ohms: 12, severity: 'Normal', value: 1 }]}
      />,
    );
    expect(screen.queryByTestId('line-Normal')).not.toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Single' }).querySelectorAll('circle')).toHaveLength(1);
    rerender(<LineChart title="Empty" points={[]} />);
    expect(screen.getByText('No valid data')).toBeInTheDocument();
  });

  it('renders feature importance bars proportional to importance', () => {
    const items: FeatureImportance[] = [
      { feature: 'resistance_ratio', label: 'Resistance ratio (Ω/Ω)', importance: 0.8 },
      { feature: 'current_a', label: 'Current (A)', importance: 0.2 },
    ];
    const { container } = render(<ImportanceChart items={items} />);
    expect(screen.getByTestId('importance-chart')).toBeInTheDocument();
    const maxBar = container.querySelector('[data-feature="resistance_ratio"] .bar-fill') as HTMLElement;
    const smallBar = container.querySelector('[data-feature="current_a"] .bar-fill') as HTMLElement;
    expect(maxBar.style.width).toBe('100%');
    expect(smallBar.style.width).toBe('25%');
    expect(screen.getByText('0.8000')).toBeInTheDocument();
    expect(screen.getByText('0.2000')).toBeInTheDocument();
  });

  it('renders an empty importance state', () => {
    render(<ImportanceChart items={null} />);
    expect(screen.getByText(/Feature importance will appear/)).toBeInTheDocument();
  });

  it('renders the fitted decision tree as SVG nodes and supports zoom', () => {
    const { container } = render(<TreeView tree={makeTree()} />);
    expect(screen.getByTestId('tree-svg')).toBeInTheDocument();
    expect(screen.getByTestId('tree-node-0')).toHaveAttribute('data-feature', 'contact_voltage_v');
    expect(screen.getByTestId('tree-node-1')).toHaveAttribute('data-feature', 'leaf');
    expect(screen.getByTestId('tree-node-2')).toHaveAttribute('data-feature', 'leaf');
    expect(screen.getByText(/3 nodes · 2 leaves · max depth 1/)).toBeInTheDocument();
    expect(screen.getByText('Contact ΔV ≤ 0.1234')).toBeInTheDocument();
    expect(container.querySelectorAll('line')).toHaveLength(2);
    fireEvent.click(screen.getByLabelText('Zoom in tree'));
    expect(screen.getByText(/zoom 115%/)).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText('Zoom out tree'));
    expect(screen.getByText(/zoom 100%/)).toBeInTheDocument();
    fireEvent.click(screen.getByText('Reset zoom'));
    expect(screen.getByText(/zoom 100%/)).toBeInTheDocument();
  });

  it('renders a placeholder when no tree exists', () => {
    render(<TreeView tree={null} />);
    expect(screen.getByText(/Tree visualization is available/)).toBeInTheDocument();
  });
});

describe('disclaimer', () => {
  it('clearly labels the pilot as a simulated research experiment', () => {
    render(<Disclaimer />);
    const note = screen.getByTestId('pilot-disclaimer');
    expect(note).toHaveTextContent('Simulated research experiment');
    expect(note).toHaveTextContent('not a validated real-world detection system');
    expect(note).toHaveTextContent('only the imported simulation dataset');
  });
});
