import { AccordionContent, AccordionItem, AccordionTrigger } from '@ambiqai/helia-ui/react/accordion';

import type { LatencyView } from '../device/latency';

function Bar({ view }: { view: LatencyView | null }) {
  return (
    <span
      className="flex h-2 w-full overflow-hidden rounded-full bg-hairline"
      data-testid="latency-bar"
      aria-hidden="true"
    >
      {view?.segments.map((segment) => (
        <span
          key={segment.label}
          title={`${segment.label} ${segment.ms.toFixed(1)} ms`}
          style={{
            width: `${String((100 * segment.ms) / view.periodMs)}%`,
            background: segment.color,
          }}
        />
      ))}
    </span>
  );
}

export function LatencyBreakdown({ view }: { view: LatencyView | null }) {
  return (
    <AccordionItem value="latency" data-testid="latency-item">
      <AccordionTrigger>
        <span className="flex min-w-0 flex-1 flex-col gap-2">
          <span>Latency breakdown</span>
          <Bar view={view} />
        </span>
      </AccordionTrigger>
      <AccordionContent>
        {view === null ? (
          <p className="text-ink-muted">Waiting for frames.</p>
        ) : (
          <div className="flex flex-col gap-3" data-testid="latency-rows">
            {view.groups.map((group) => (
              <div key={group.title}>
                <p className="text-caption font-semibold tracking-wide text-ink-muted uppercase">{group.title}</p>
                {group.rows.map((row) => (
                  <div
                    key={row.label}
                    className={`grid grid-cols-[10px_minmax(0,1fr)_auto_2.5rem] items-center gap-2 py-1 text-label tabular-nums ${
                      row.kind === 'total'
                        ? 'mt-1 border-t border-hairline pt-2 font-semibold text-ink'
                        : row.kind === 'parallel'
                          ? 'text-ink-muted'
                          : 'text-ink'
                    }`}
                    title={row.label}
                  >
                    <span
                      className="size-2.5 rounded-xs"
                      style={row.color ? { background: row.color } : undefined}
                    />
                    <span className="truncate">{row.label}</span>
                    <span className="text-right">{row.ms.toFixed(1)}</span>
                    <span className="text-right text-ink-muted">
                      {row.share === null ? '' : `${row.share.toFixed(0)}%`}
                    </span>
                  </div>
                ))}
              </div>
            ))}
            <p className="text-caption text-ink-muted">
              A running average over the last few frames, from the board's timers, in milliseconds. Parallel stages overlap the pipeline and
              are not part of the frame time.
            </p>
          </div>
        )}
      </AccordionContent>
    </AccordionItem>
  );
}
