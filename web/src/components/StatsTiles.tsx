import { Card, CardContent } from '@ambiqai/helia-ui/react/card';

import type { StreamSnapshot } from '../device/use-stream';

function Tile({ label, value, testId }: { label: string; value: string; testId: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-caption text-ink-muted">{label}</dt>
      <dd className="text-card-title font-semibold tabular-nums text-ink" data-testid={testId}>
        {value}
      </dd>
    </div>
  );
}

export function StatsTiles({ snapshot }: { snapshot: StreamSnapshot }) {
  const dash = '–';
  return (
    <Card
      className="py-4"
      data-testid="stream-stats"
      data-drawn={snapshot.drawn}
      data-packets={snapshot.packets}
    >
      <CardContent>
        <dl className="grid grid-cols-2 gap-4">
          <Tile label="Frame rate" value={snapshot.fps > 0 ? snapshot.fps.toFixed(1) : dash} testId="stat-fps" />
          <Tile
            label="Latency"
            value={snapshot.captureToHostMs === null ? dash : `${snapshot.captureToHostMs.toFixed(0)} ms`}
            testId="stat-latency"
          />
          <Tile
            label="Inference"
            value={snapshot.inferenceMs === null ? dash : `${snapshot.inferenceMs.toFixed(1)} ms`}
            testId="stat-inference"
          />
          <Tile
            label="Regions"
            value={snapshot.regions === null ? dash : String(snapshot.regions)}
            testId="stat-regions"
          />
        </dl>
      </CardContent>
    </Card>
  );
}
