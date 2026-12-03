import { FLAG_JPEG, TIMING_FIELDS, type TimingsMs } from './protocol.ts';
import {
  Emitter,
  type ClosedListener,
  type ConnectInfo,
  type FrameListener,
  type FrameSource,
  type SourceSupport,
} from './source.ts';
import { DEMO_INFO } from '../demo-info.ts';

const WIDTH = 320;
const HEIGHT = 240;
const PERIOD_MS = 1000 / DEMO_INFO.fps;
const SERIAL = 'FB-simulated';

// Stage times in milliseconds, the board's measured means from docs/performance.md.
const BASE_TIMINGS: TimingsMs = {
  captureWait: 8.1,
  cameraTransfer: 9.5,
  decode: 3.6,
  preprocess: 1.5,
  inference: 73.0,
  postprocess: 0.1,
  blur: 0.9,
  pipeline: 81.1,
  downsample: 0,
  crc: 0.4,
  usbSend: 5.7,
  framePeriod: PERIOD_MS,
  encode: 2.3,
  frameAge: 26.7,
};

function jittered(sequence: number): TimingsMs {
  const wobble = 1 + 0.03 * Math.sin(sequence / 5);
  const timings = {} as TimingsMs;
  for (const key of TIMING_FIELDS) timings[key] = BASE_TIMINGS[key] * wobble;
  return timings;
}

// A synthetic stream for development, tests and previews without a board: a moving, blurred "face" over a gradient.
// Selected with ?source=simulated; the page labels it, because its numbers are not measurements.
export class SimulatedFrameSource implements FrameSource {
  readonly id = 'simulated' as const;
  readonly label = 'Simulator';

  private readonly frames = new Emitter<Parameters<FrameListener>[0]>();
  private readonly closed = new Emitter<unknown>();
  private timer: ReturnType<typeof setInterval> | undefined;
  private sequence = 0;
  private busy = false;

  support(): SourceSupport {
    return { supported: true };
  }

  connect(): Promise<ConnectInfo> {
    this.stop();
    this.timer = setInterval(() => {
      void this.emitFrame();
    }, PERIOD_MS);
    return Promise.resolve({ boardSerial: SERIAL });
  }

  disconnect(): Promise<void> {
    this.stop();
    return Promise.resolve();
  }

  onFrame(listener: FrameListener): () => void {
    return this.frames.add(listener);
  }

  onClosed(listener: ClosedListener): () => void {
    return this.closed.add(listener);
  }

  private stop(): void {
    if (this.timer !== undefined) clearInterval(this.timer);
    this.timer = undefined;
  }

  private async emitFrame(): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    try {
      const sequence = (this.sequence += 1);
      const canvas = document.createElement('canvas');
      canvas.width = WIDTH;
      canvas.height = HEIGHT;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      const gradient = ctx.createLinearGradient(0, 0, WIDTH, HEIGHT);
      gradient.addColorStop(0, '#1d3b53');
      gradient.addColorStop(1, '#3d6b5a');
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, WIDTH, HEIGHT);
      const t = sequence / 12;
      ctx.filter = 'blur(10px)';
      ctx.fillStyle = '#d8b08a';
      ctx.beginPath();
      ctx.ellipse(
        WIDTH / 2 + 70 * Math.sin(t),
        HEIGHT / 2 + 20 * Math.cos(t * 1.3),
        42,
        54,
        0,
        0,
        Math.PI * 2,
      );
      ctx.fill();
      const blob = await new Promise<Blob | null>((resolve) => {
        canvas.toBlob(resolve, 'image/jpeg', 0.75);
      });
      if (!blob || this.timer === undefined) return;
      this.frames.emit({
        width: WIDTH,
        height: HEIGHT,
        sequence,
        payload: new Uint8Array(await blob.arrayBuffer()),
        deviceFps: DEMO_INFO.fps,
        regions: 1,
        flags: FLAG_JPEG,
        jpeg: true,
        timingsMs: jittered(sequence),
      });
    } finally {
      this.busy = false;
    }
  }
}
