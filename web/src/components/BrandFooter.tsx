import ambiqLogo from '@ambiqai/helia-ui/starlight/ambiq-logo.svg?url';

import { AMBIQ_URL, FOOTER_LINKS } from '../brand';

/*
 * The Ambiq wordmark, drawn as a mask so it takes the text colour in both themes (the same technique as
 * helia-ui's AmbiqLogo component, which is Astro-only).
 */
function AmbiqWordmark() {
  return (
    <span
      role="img"
      aria-label="Ambiq"
      className="inline-block bg-current"
      style={{
        aspectRatio: '1280 / 368.633667',
        width: '8rem',
        mask: `url("${ambiqLogo}") center / contain no-repeat`,
        WebkitMask: `url("${ambiqLogo}") center / contain no-repeat`,
      }}
    />
  );
}

export function BrandFooter() {
  return (
    <footer
      className="border-t border-hairline bg-surface-paper px-4 py-6 text-ink-secondary"
      data-testid="brand-footer"
    >
      <div className="mx-auto grid max-w-7xl gap-4 md:grid-cols-2">
        <div className="flex flex-col items-start gap-2">
          <a href={AMBIQ_URL} target="_blank" rel="noopener noreferrer" aria-label="Ambiq home" className="text-ink">
            <AmbiqWordmark />
          </a>
          <p className="text-label">
            The heliaAI software platform runs across Ambiq SoCs powered by the Ambiq SPOT platform.
          </p>
          <p className="text-caption text-ink-muted">© {new Date().getFullYear()} Ambiq Micro, Inc.</p>
        </div>
        <nav aria-label="Footer" className="flex flex-wrap content-start gap-x-5 gap-y-2 md:justify-end">
          {FOOTER_LINKS.map((link) => (
            <a
              key={link.label}
              href={link.href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-label font-semibold text-ink underline-offset-4 hover:underline"
            >
              {link.label}
            </a>
          ))}
        </nav>
      </div>
    </footer>
  );
}
