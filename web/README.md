# Face Blur web page

The page at https://ambiqai.github.io/face-blur/: a live dashboard of the blurred camera stream, with board setup and
flashing in a dialog. It is a Vite + React + TypeScript app on the HELIA web-app template
(`AmbiqAI/helia-ui/templates/web-app`) and uses the `@ambiqai/helia-ui` components and tokens.

## Run it

Node.js 22.12 or newer. From this directory:

```bash
npm ci
npm run dev
```

Open the printed address in Chrome or Edge (WebUSB). `?source=simulated` streams a synthetic picture, so the page can
be developed and tested without a board; the page labels it as simulated.

To flash from the page you need a staged firmware image (the Pages workflow stages the one it builds):

```bash
python3 ../tools/stage_firmware.py ../app/build/apollo330mP_evb/nsx_face_blur_app.bin --version <firmware version>
```

## Checks

| Command | What it does |
|---|---|
| `npm run check` | `tsc --noEmit` |
| `npm run lint` | ESLint with the type-checked rules |
| `npm run test:unit` | Node tests: the USB packet parser and session, the firmware checks, the latency maths, the vendored flasher |
| `npm test` | Playwright smoke test against the production build, with the simulated stream |
| `npm run build` | Production build into `dist/` |

`PW_CHANNEL=chrome npm test` runs the smoke test in an installed Chrome when the headless shell is not installed.
The Pages workflow runs all of them before it deploys, and CI runs them on pull requests.

## Layout

| Path | Contents |
|---|---|
| `src/device/` | `protocol.ts` (wire format, parser, WebUSB session), `firmware.ts` (build-info checks), `flash.ts` (flashing), `latency.ts` (breakdown maths), `use-stream.ts` (newest-frame drawing), the board and simulated `FrameSource`s |
| `src/components/` | The dashboard, the platform band, the setup dialog and the footer |
| `src/brand.ts`, `src/demo-info.ts` | Links and wording for the heliaAI platform; the figures the page quotes from the repository docs |
| `public/vendor/helia-flash/` | The vendored browser flasher ([VENDORED.md](public/vendor/helia-flash/VENDORED.md)) |
| `public/firmware/` | The staged firmware image (not committed) |

## Notes

- The page is served from `/face-blur/` on Pages; the workflow passes `BASE_PATH`. Local builds use `/`.
- Vite hashes the app's own files. The vendored flasher is not hashed, so its import carries `?v=dev`, which the
  Pages workflow replaces with the commit.
- `@ambiqai/helia-ui` is a git dependency pinned to a tag in `package.json`; update the tag and `package-lock.json`
  together.
- Wording follows the HELIA AI Developer Hub's brand language: "heliaAI platform", not "HELIA AI platform".
