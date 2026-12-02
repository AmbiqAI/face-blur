import { Button } from '@ambiqai/helia-ui/react/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@ambiqai/helia-ui/react/card';

import { HUB_URL, PLATFORM_PRODUCTS } from '../brand';
import { DEMO_INFO } from '../demo-info';

interface Step {
  label: string;
  product: string;
  detail: string;
}

// What each stage of this demo's path from model to board is, with the measured figures from docs/performance.md.
const STEPS: readonly Step[] = [
  { label: 'Train', product: 'Your framework', detail: 'Train the model and export it as INT8 TFLite.' },
  {
    label: 'Compile',
    product: 'heliaAOT',
    detail: `${DEMO_INFO.macs.split(',')[0] ?? ''} become plain C with static memory: no heap, no interpreter.`,
  },
  { label: 'Flash', product: 'From the browser', detail: 'Program the board over WebUSB, as on this page.' },
  {
    label: 'Run',
    product: 'Apollo330P',
    detail: `${DEMO_INFO.inferenceMs.toFixed(0)} ms inference, ${DEMO_INFO.fps} fps, entirely on the board.`,
  },
];

export function PlatformBand() {
  return (
    <section className="px-4 pb-6" aria-labelledby="platform-title" data-testid="platform-band">
      <Card className="mx-auto max-w-7xl">
        <CardHeader>
          <CardTitle id="platform-title" className="text-2xl">
            Built on the heliaAI platform
          </CardTitle>
          <CardDescription>
            The heliaAI platform is the foundational software layer of the HELIA AI ecosystem: models, kernels,
            compiler and tools for efficient edge AI on Ambiq silicon.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-5">
          <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {STEPS.map((step, index) => (
              <li key={step.label} className="rounded-lg border border-hairline bg-surface-muted p-4">
                <p className="text-caption text-ink-muted">
                  {index + 1}. {step.label}
                </p>
                <p className="text-card-title font-semibold text-ink">{step.product}</p>
                <p className="text-label text-ink-secondary">{step.detail}</p>
              </li>
            ))}
          </ol>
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
          <div className="flex flex-wrap gap-3">
            <Button asChild>
              <a href={HUB_URL} target="_blank" rel="noopener noreferrer" data-testid="band-cta">
                Explore the HELIA AI Developer Hub →
              </a>
            </Button>
            <Button asChild variant="outline">
              <a href="https://ambiq.com/ai/heliaaot/" target="_blank" rel="noopener noreferrer">
                Compile your model with heliaAOT
              </a>
            </Button>
          </div>
        </CardContent>
      </Card>
    </section>
  );
}
