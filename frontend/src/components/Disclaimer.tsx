export function Disclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <div className="disclaimer" role="note" data-testid="pilot-disclaimer">
      <strong>Simulated research experiment</strong>
      This decision-tree module is a simulated research experiment for studying loose electrical
      connections in modeled DC circuits. It is not a validated real-world detection system
      {compact ? '.' : ' and its metrics describe only the imported simulation dataset.'}
    </div>
  );
}
