import { Button } from '@ambiqai/helia-ui/react/button';

import { HUB_URL } from '../brand';

export function HeroLine() {
  return (
    <section
      className="border-b border-hairline bg-surface-muted px-4 py-4"
      aria-label="About this demo"
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-x-6 gap-y-3">
        <div className="min-w-0 flex-1 basis-96">
          <p className="text-card-title font-semibold text-ink">
            Edge AI that keeps faces private, built on the heliaAI platform.
          </p>
          <p className="text-label text-ink-secondary">
            The faces are blurred on the Apollo330P itself, before any image leaves the board. Ambiq silicon,
            compiled with heliaAOT.
          </p>
        </div>
        <Button asChild>
          <a href={HUB_URL} target="_blank" rel="noopener noreferrer" data-testid="hero-cta">
            Build yours on the Hub →
          </a>
        </Button>
      </div>
    </section>
  );
}
