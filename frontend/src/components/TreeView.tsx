import { useEffect, useState } from 'react';
import type { DecisionTreeExport, TreeNode } from '../types';
import { fmt } from '../utils';

const NODE_WIDTH = 178;
const NODE_HEIGHT = 64;
const H_GAP = 18;
const V_GAP = 34;
const PADDING = 18;

const FEATURE_SHORT_LABELS: Record<string, string> = {
  contact_voltage_v: 'Contact ΔV',
  current_a: 'Current',
  estimated_contact_resistance_ohm: 'Estimated R',
  load_ohms: 'Load R',
  load_normalized_resistance: 'Load-normalized R',
  resistance_ratio: 'Resistance ratio',
  contact_power_w: 'Contact power',
};

interface PositionedNode {
  node: TreeNode;
  x: number;
  y: number;
}

interface EdgeLine {
  key: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

function buildLayout(root: TreeNode) {
  let cursor = PADDING;
  const nodes: PositionedNode[] = [];
  const edges: EdgeLine[] = [];

  const place = (node: TreeNode, depth: number): number => {
    let center: number;
    let leftCenter: number | null = null;
    let rightCenter: number | null = null;
    if (node.left || node.right) {
      if (node.left) leftCenter = place(node.left, depth + 1);
      if (node.right) rightCenter = place(node.right, depth + 1);
      if (leftCenter !== null && rightCenter !== null) center = (leftCenter + rightCenter) / 2;
      else center = (leftCenter ?? rightCenter) as number;
    } else {
      center = cursor + NODE_WIDTH / 2;
      cursor += NODE_WIDTH + H_GAP;
    }
    const y = PADDING + depth * (NODE_HEIGHT + V_GAP);
    const x = center - NODE_WIDTH / 2;
    nodes.push({ node, x, y });
    const childY = PADDING + (depth + 1) * (NODE_HEIGHT + V_GAP);
    if (leftCenter !== null) {
      edges.push({ key: `${node.id}-left`, x1: center, y1: y + NODE_HEIGHT, x2: leftCenter, y2: childY });
    }
    if (rightCenter !== null) {
      edges.push({ key: `${node.id}-right`, x1: center, y1: y + NODE_HEIGHT, x2: rightCenter, y2: childY });
    }
    return center;
  };

  place(root, 0);
  const width = Math.max(...nodes.map((item) => item.x + NODE_WIDTH)) + PADDING;
  const height = Math.max(...nodes.map((item) => item.y + NODE_HEIGHT)) + PADDING;
  return { nodes, edges, width, height };
}

export function TreeView({ tree }: { tree: DecisionTreeExport | null | undefined }) {
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    setZoom(1);
  }, [tree?.root.id, tree?.node_count]);

  if (!tree || !tree.root) {
    return <div className="empty-card">Tree visualization is available for trained Decision Tree models.</div>;
  }

  const { nodes, edges, width, height } = buildLayout(tree.root);

  return (
    <div className="tree-shell">
      <div className="tree-toolbar">
        <span>
          {tree.node_count} nodes · {tree.leaf_count} leaves · max depth {tree.max_depth} · zoom{' '}
          {Math.round(zoom * 100)}%{tree.class_weighted ? ' · class-weighted node counts' : ''}
        </span>
        <span>
          <button
            type="button"
            className="btn"
            onClick={() => setZoom((value) => Math.max(0.35, Number((value - 0.15).toFixed(2))))}
            aria-label="Zoom out tree"
          >
            −
          </button>{' '}
          <button
            type="button"
            className="btn"
            onClick={() => setZoom((value) => Math.min(1.8, Number((value + 0.15).toFixed(2))))}
            aria-label="Zoom in tree"
          >
            +
          </button>{' '}
          <button type="button" className="btn" onClick={() => setZoom(1)}>
            Reset zoom
          </button>
        </span>
      </div>
      <div className="tree-scroll">
        <svg
          className="tree-svg"
          data-testid="tree-svg"
          role="img"
          aria-label="Decision tree visualization"
          width={Math.round(width * zoom)}
          height={Math.round(height * zoom)}
          viewBox={`0 0 ${width} ${height}`}
        >
          <title>Decision tree with {tree.node_count} nodes{tree.class_weighted ? ' (class-weighted counts)' : ''}</title>
          {edges.map((edge) => (
            <line
              key={edge.key}
              x1={edge.x1}
              y1={edge.y1}
              x2={edge.x2}
              y2={edge.y2}
              className="tree-edge"
              strokeWidth="1.4"
            />
          ))}
          {nodes.map(({ node, x, y }) => {
            const isLeaf = !node.left && !node.right;
            const isFaulty = node.predicted_class === 1;
            const featureShort = node.feature ? FEATURE_SHORT_LABELS[node.feature] ?? node.feature : '';
            const firstLine = isLeaf
              ? `Leaf · ${node.predicted_label}`
              : `${featureShort} ≤ ${fmt(node.threshold, 4)}`;
            const centerX = x + NODE_WIDTH / 2;
            return (
              <g
                key={node.id}
                className={isFaulty ? 'tn faulty' : 'tn ok'}
                data-testid={`tree-node-${node.id}`}
                data-feature={node.feature ?? 'leaf'}
              >
                <title>
                  {isLeaf
                    ? `Leaf predicting ${node.predicted_label}`
                    : `${node.feature_label} <= ${fmt(node.threshold, 6)}`}
                  {` · ${tree.class_weighted ? 'weighted samples' : 'samples'} ${node.samples} · Normal ${node.counts[0]} / Faulty ${node.counts[1]}`}
                </title>
                <rect
                  x={x}
                  y={y}
                  width={NODE_WIDTH}
                  height={NODE_HEIGHT}
                  rx="8"
                  className="tree-node-box"
                  strokeWidth={isLeaf ? 2.1 : 1.3}
                />
                <text
                  x={centerX}
                  y={y + 16}
                  textAnchor="middle"
                  className="tn-title"
                  fontSize="9.5"
                  fontWeight={isLeaf ? 650 : 700}
                >
                  {firstLine}
                </text>
                <text x={centerX} y={y + 32} textAnchor="middle" className="tn-meta" fontSize="9">
                  impurity {fmt(node.impurity, 3)} · n={node.samples}
                </text>
                <text x={centerX} y={y + 48} textAnchor="middle" className="tn-counts" fontSize="9">
                  Normal {node.counts[0]} · Faulty {node.counts[1]}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}
