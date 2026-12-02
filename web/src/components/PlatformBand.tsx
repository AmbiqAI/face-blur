import { Button } from '@ambiqai/helia-ui/react/button';
import { Card, CardContent, CardHeader, CardTitle } from '@ambiqai/helia-ui/react/card';

import { HUB_URL, PLATFORM_PRODUCTS } from '../brand';
import { DEMO_INFO } from '../demo-info';

interface Step {
  label: string;
  product: string;
  detail: string;
}

// What each stage of this demo's path from model to board is, with the measured figures from docs/performance.md.
const STEPS: readonly Step[] = [
  { label: 'Train', product: 'Your framework', detail: 'Export an INT8 TFLite model.' },
  {
    label: 'Compile',
    product: 'heliaAOT',
    detail: `${DEMO_INFO.macs.split(',')[0] ?? ''} become plain C, no heap.`,
  },
  { label: 'Flash', product: 'From the browser', detail: 'Program the board over WebUSB.' },
  {
    label: 'Run',
    product: 'Apollo330P',
    detail: `${DEMO_INFO.inferenceMs.toFixed(0)} ms inference, ${String(DEMO_INFO.fps)} fps.`,
  },
];

export function PlatformBand() {
  return (
    <section
      className="mx-auto w-full max-w-7xl px-4 pt-4"
      aria-labelledby="platform-title"
      data-testid="platform-band"
    >
      <Card className="gap-3 py-4 [--helia-card-pad:1rem]">
        <CardHeader className="gap-0 pb-0">
          <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
              <CardTitle id="platform-title" className="text-2xl">
                Built on the heliaAI platform
              </CardTitle>
              <ul className="flex flex-wrap items-center gap-2" aria-label="The heliaAI platform">
                {PLATFORM_PRODUCTS.map((product) => (
                  <li key={product.name}>
                    {product.href ? (
                      <a
                        href={product.href}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-flex rounded-pill border border-hairline px-3 py-1 text-label font-semibold text-ink hover:bg-subtle"
                      >
                        {product.name}
                      </a>
                    ) : (
                      <span className="inline-flex rounded-pill border border-hairline px-3 py-1 text-label font-semibold text-ink">
                        {product.name}
                      </span>
                    )}
                  </li>
                ))}
              </ul>
            </div>
            <Button asChild>
              <a href={HUB_URL} target="_blank" rel="noopener noreferrer" data-testid="band-cta">
                Explore the HELIA AI Developer Hub →
              </a>
            </Button>
          </div>
        </CardHeader>
        <CardContent>
          <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((step, index) => (
              <li key={step.label} className="rounded-lg border border-hairline bg-surface-muted p-3">
                <p className="text-caption text-ink-muted">
                  {index + 1}. {step.label}
                </p>
                <p className="text-card-title font-semibold text-ink">{step.product}</p>
                <p className="text-label text-ink-secondary">{step.detail}</p>
              </li>
            ))}
          </ol>
        </CardContent>
      </Card>
    </section>
  );
}
