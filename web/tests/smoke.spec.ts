import { expect, test, type Page } from '@playwright/test';

const GOOD_BUILD_INFO = {
  board: 'apollo330mP_evb',
  device: 'AP330MPA-CBR',
  address: 0x00410000,
  image: 'face-blur-apollo330mP_evb.bin',
  bytes: 351628,
  sha256: 'a'.repeat(64),
  version: 'test123456ab',
  built: '2026-12-01T00:00:00Z',
};

/* Comfortably over the package's longest transition, which the design rules cap at 200ms. */
const THEME_TRANSITION_MS = 400;

async function setTheme(page: Page, label: 'Light' | 'Dark') {
  await page.getByTestId('theme-select').click();
  await page.getByRole('option', { name: label, exact: true }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', label.toLowerCase());
  await page.waitForTimeout(THEME_TRANSITION_MS);
}

async function drawn(page: Page): Promise<number> {
  return Number(await page.getByTestId('stream-stats').getAttribute('data-drawn'));
}

test('the page advertises the heliaAI platform without any interaction', async ({ page }) => {
  await page.goto('/?source=simulated');

  const tag = page.getByTestId('platform-tag');
  await expect(tag).toBeVisible();
  await expect(tag).toHaveText('heliaAI platform');
  // The platform band is the first thing under the top bar, visible without scrolling.
  await expect(page.getByTestId('platform-band')).toBeInViewport();
  await expect(page.getByTestId('platform-band')).toContainText('Built on the heliaAI platform');
  await expect(page.getByTestId('band-cta')).toBeInViewport();
  await expect(page.getByTestId('brand-footer')).toBeVisible();
  await expect(page.getByRole('img', { name: 'Ambiq' })).toBeVisible();

  // The wording follows the brand guide: never "HELIA AI platform".
  expect(await page.locator('body').innerText()).not.toMatch(/HELIA AI platform|heliaFLASH/);

  // Every link that leaves the site opens safely and goes somewhere real.
  const links = await page.locator('a[href^="http"]').evaluateAll((anchors) =>
    anchors.map((a) => ({
      href: a.getAttribute('href') ?? '',
      rel: a.getAttribute('rel') ?? '',
      target: a.getAttribute('target') ?? '',
    })),
  );
  expect(links.length).toBeGreaterThan(5);
  for (const link of links) {
    expect(link.href).toMatch(/^https:\/\//);
    expect(link.target).toBe('_blank');
    expect(link.rel).toContain('noopener');
  }
});

test('the simulated stream fills the dashboard and the sections open', async ({ page }, testInfo) => {
  await page.goto('/?source=simulated');

  const badge = page.getByTestId('connection-badge');
  await expect(badge).toHaveAttribute('data-state', 'disconnected');
  await expect(page.getByTestId('video-empty')).toBeVisible();
  await expect(page.getByTestId('simulated-badge')).toBeVisible();
  await page.screenshot({ path: testInfo.outputPath('empty-state.png') });
  // Simulated runs never open the first-visit dialog.
  await expect(page.getByTestId('setup-dialog')).toHaveCount(0);

  await page.getByTestId('connect-button').click();
  await expect(badge).toHaveAttribute('data-state', 'connected');
  await expect(page.getByTestId('video-canvas')).toBeVisible();
  await expect.poll(() => drawn(page)).toBeGreaterThan(3);

  // The statistics window closes once a second.
  await expect(page.getByTestId('stat-fps')).not.toHaveText('–', { timeout: 5000 });
  await expect(page.getByTestId('stat-latency')).toContainText('ms');
  await expect(page.getByTestId('stat-inference')).toContainText('ms');

  // Collapsed by default, the bar is still there; the detail opens on demand.
  await expect(page.getByTestId('latency-rows')).toHaveCount(0);
  await expect(page.getByTestId('latency-bar')).toBeVisible();
  await page.getByRole('button', { name: /Latency breakdown/ }).click();
  await expect(page.getByTestId('latency-rows')).toBeVisible();
  await expect(page.getByTestId('latency-rows')).toContainText('Capture to host');
  // The breakdown follows every drawn frame, so its values move within a second.
  const seen = new Set<string>();
  for (let i = 0; i < 12; i += 1) {
    seen.add((await page.locator('[data-testid="latency-rows"] [title="Inference"]').textContent()) ?? '');
    await page.waitForTimeout(100);
  }
  expect(seen.size).toBeGreaterThan(2);
  await page.getByRole('button', { name: 'About this demo' }).click();
  await expect(page.getByTestId('about-item')).toContainText('36.2 M MACs');

  // Frames are drawn at display rate or slower, never one render per received packet beyond that.
  const before = await drawn(page);
  await page.waitForTimeout(2000);
  const rate = (await drawn(page) - before) / 2;
  expect(rate).toBeGreaterThan(5);
  expect(rate).toBeLessThan(40);

  await page.getByTestId('connect-button').click();
  await expect(badge).toHaveAttribute('data-state', 'disconnected');
  await expect(page.getByTestId('video-empty')).toBeVisible();
  await expect(page.getByTestId('stat-fps')).toHaveText('–');
});

test('the setup dialog opens on the first visit, flashes from build-info and closes with Escape', async ({
  page,
}, testInfo) => {
  await page.route('**/firmware/build-info.json', (route) => route.fulfill({ json: GOOD_BUILD_INFO }));
  await page.goto('/');

  const dialog = page.getByTestId('setup-dialog');
  await expect(dialog).toBeVisible();
  await expect(dialog).toContainText('Wire');
  await expect(dialog).toContainText('GPIO 17');
  await expect(page.getByTestId('fw-version')).toHaveText('test123456ab');
  await expect(page.getByTestId('flash-button')).toBeEnabled();
  await expect(dialog).not.toContainText('heliaFLASH');
  await page.screenshot({ path: testInfo.outputPath('setup-dialog.png') });

  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);

  // Remembered: a reload does not open it again, the button does.
  await page.reload();
  await expect(page.getByTestId('setup-dialog')).toHaveCount(0);
  await page.getByTestId('setup-button').click();
  await expect(page.getByTestId('setup-dialog')).toBeVisible();
});

test('a missing firmware image is reported, not hidden', async ({ page }) => {
  await page.route('**/firmware/build-info.json', (route) => route.fulfill({ status: 404, body: 'no' }));
  await page.goto('/');
  await expect(page.getByTestId('flash-status')).toContainText('Firmware unavailable');
  await expect(page.getByTestId('flash-button')).toBeDisabled();
});

test('a corrupt build-info is refused', async ({ page }) => {
  await page.route('**/firmware/build-info.json', (route) =>
    route.fulfill({ json: { ...GOOD_BUILD_INFO, device: 'AP510NFA-CBR' } }),
  );
  await page.goto('/');
  await expect(page.getByTestId('flash-status')).toContainText('firmware is for AP510NFA-CBR');
  await expect(page.getByTestId('flash-button')).toBeDisabled();
});

for (const viewport of [
  { name: '1280', width: 1280, height: 800 },
  { name: '390', width: 390, height: 844 },
]) {
  test(`renders at ${viewport.name} in both themes without horizontal scroll`, async ({ page }, testInfo) => {
    await page.setViewportSize({ width: viewport.width, height: viewport.height });
    await page.goto('/?source=simulated');
    await page.getByTestId('connect-button').click();
    await expect(page.getByTestId('connection-badge')).toHaveAttribute('data-state', 'connected');
    await expect(page.getByTestId('stat-fps')).not.toHaveText('–', { timeout: 5000 });

    for (const label of ['Light', 'Dark'] as const) {
      await setTheme(page, label);
      const overflow = await page.evaluate(
        () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
      );
      expect(overflow).toBeLessThanOrEqual(0);
      await page.screenshot({
        path: testInfo.outputPath(`app-${viewport.name}-${label.toLowerCase()}.png`),
        fullPage: true,
      });
    }
  });
}

for (const width of [1280, 1600, 1920]) {
  test(`the platform band lines up with the dashboard below it at ${String(width)}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await page.goto('/?source=simulated');
    const band = await page.getByTestId('platform-band').locator('[data-slot="card"]').boundingBox();
    const video = await page.getByTestId('video-panel').boundingBox();
    const stats = await page.getByTestId('stream-stats').boundingBox();
    expect(band && video && stats).toBeTruthy();
    if (!band || !video || !stats) return;
    expect(Math.abs(band.x - video.x)).toBeLessThanOrEqual(1);
    expect(Math.abs(band.x + band.width - (stats.x + stats.width))).toBeLessThanOrEqual(1);
    // Thin: the band leaves the video in view on a laptop-height screen.
    expect(band.height).toBeLessThan(240);
  });
}
