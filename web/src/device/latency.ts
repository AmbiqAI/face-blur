import { TIMING_FIELDS, type TimingName, type TimingsMs } from './protocol.ts';

// Serial stages add up to the frame period; parallel ones overlap it. Labels follow the frame type:
// JPEG frames are blurred in the DCT domain (entropy decode, coefficient blur, re-encode).
export const SERIAL_STAGES: readonly (readonly [
  TimingName,
  string,
  string,
  string,
])[] = [
  ['captureWait', 'Camera wait', 'Camera wait', '#8b8b84'],
  ['decode', 'JPEG decode', 'Entropy decode', '#e0a030'],
  ['preprocess', 'Input prep', 'Input prep', '#c66bd6'],
  ['inference', 'Inference', 'Inference', '#1f6feb'],
  ['postprocess', 'Post-process', 'Post-process', '#20a39e'],
  ['blur', 'Blur', 'DCT blur', '#d9534f'],
  ['encode', 'Re-encode', 'Re-encode', '#5b6abf'],
  ['downsample', 'USB downsample', 'USB downsample', '#7aa33a'],
  ['crc', 'CRC32', 'CRC32', '#a07850'],
];
export const PARALLEL_STAGES: readonly (readonly [TimingName, string])[] = [
  ['cameraTransfer', 'Camera SPI (DMA)'],
  ['usbSend', 'USB send'],
];
export const OTHER_COLOR = '#cfcfc8';

export interface LatencyRow {
  label: string;
  ms: number;
  /** Share of the frame period in percent, or null for rows that are not part of it. */
  share: number | null;
  color?: string;
  kind?: 'total' | 'parallel';
}
export interface LatencyGroup {
  title: string;
  rows: LatencyRow[];
}
export interface LatencySegment {
  ms: number;
  color: string;
  label: string;
}
export interface LatencyView {
  groups: LatencyGroup[];
  segments: LatencySegment[];
  periodMs: number;
  fps: number;
  /** Capture to host: how old a frame is when it reaches this page (before the browser decodes it). */
  captureToHostMs: number;
}

// Sums timings over a window of frames and returns their mean.
export class LatencyWindow {
  private sum: TimingsMs | null = null;
  private count = 0;

  add(timings: TimingsMs): void {
    this.sum ??= Object.fromEntries(
      TIMING_FIELDS.map((k) => [k, 0]),
    ) as TimingsMs;
    for (const key of TIMING_FIELDS) this.sum[key] += timings[key];
    this.count += 1;
  }

  /** The mean over the frames added since the last reset, or null when there are none. */
  average(): TimingsMs | null {
    const sum = this.sum;
    if (!sum || this.count === 0) return null;
    const mean = {} as TimingsMs;
    for (const key of TIMING_FIELDS) mean[key] = sum[key] / this.count;
    return mean;
  }

  reset(): void {
    this.sum = null;
    this.count = 0;
  }
}

/** Weight of the newest frame in the live breakdown: about the last ten frames, so the figures move but do not jitter. */
export const BREAKDOWN_SMOOTHING = 0.1;

// An exponential moving average of the per-frame timings, for the breakdown that follows every frame.
export class LatencySmoother {
  private value: TimingsMs | null = null;
  private readonly weight: number;

  constructor(weight: number = BREAKDOWN_SMOOTHING) {
    if (!(weight > 0 && weight <= 1)) throw new RangeError('smoothing weight must be in (0, 1]');
    this.weight = weight;
  }

  /** Folds one frame's timings in and returns the smoothed timings. */
  add(timings: TimingsMs): TimingsMs {
    const value = this.value;
    if (value === null) {
      this.value = { ...timings };
      return { ...timings };
    }
    for (const key of TIMING_FIELDS) value[key] += this.weight * (timings[key] - value[key]);
    return { ...value };
  }

  reset(): void {
    this.value = null;
  }
}

export function summarizeLatency(
  avg: TimingsMs,
  jpeg: boolean,
  viewerFps: number,
): LatencyView | null {
  const serial = SERIAL_STAGES.reduce((s, [k]) => s + avg[k], 0);
  // The first frame after a connect has no previous frame to time against.
  const period = avg.framePeriod > 0 ? avg.framePeriod : serial;
  if (!(period > 0)) return null;
  const other = Math.max(0, period - serial);

  const pipeline: LatencyRow[] = [];
  const segments: LatencySegment[] = [];
  for (const [key, pixelLabel, jpegLabel, color] of SERIAL_STAGES) {
    if ((key === 'downsample' || key === 'encode') && !(avg[key] > 0)) continue;
    const label = jpeg ? jpegLabel : pixelLabel;
    pipeline.push({ label, ms: avg[key], share: (100 * avg[key]) / period, color });
    segments.push({ ms: avg[key], color, label });
  }
  pipeline.push({
    label: 'Other (loop, USB pump)',
    ms: other,
    share: (100 * other) / period,
    color: OTHER_COLOR,
  });
  segments.push({ ms: other, color: OTHER_COLOR, label: 'Other' });
  const fps = 1000 / period;
  pipeline.push({
    label: `Frame period · ${fps.toFixed(1)} fps`,
    ms: period,
    share: 100,
    kind: 'total',
  });

  const parallel: LatencyRow[] = PARALLEL_STAGES.map(([key, label]) => ({
    label,
    ms: avg[key],
    share: null,
    kind: 'parallel' as const,
  }));

  const captureToHostMs = avg.frameAge + avg.pipeline + avg.usbSend;
  const capture: LatencyRow[] = [
    { label: 'Camera frame age', ms: avg.frameAge, share: null, kind: 'parallel' },
    { label: 'Pipeline (decode to encode)', ms: avg.pipeline, share: null, kind: 'parallel' },
    { label: 'USB send', ms: avg.usbSend, share: null, kind: 'parallel' },
    { label: 'Total', ms: captureToHostMs, share: null, kind: 'total' },
  ];
  if (viewerFps > 0) {
    capture.push({
      label: `Viewer interval · ${viewerFps.toFixed(1)} fps`,
      ms: 1000 / viewerFps,
      share: null,
      kind: 'parallel',
    });
  }
  return {
    groups: [
      { title: 'Pipeline', rows: pipeline },
      { title: 'In parallel', rows: parallel },
      { title: 'Capture to host', rows: capture },
    ],
    segments,
    periodMs: period,
    fps,
    captureToHostMs,
  };
}
