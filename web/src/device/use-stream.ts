import { useCallback, useEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';

import { LatencySmoother, LatencyWindow, summarizeLatency, type LatencyView } from './latency.ts';
import { FLAG_FALLBACK, FLAG_JPEG, rgb565ToRgba, statusMessage, type Packet } from './protocol.ts';
import type { FrameSource } from './source.ts';

/*
 * Frames arrive at the camera's pace, from a USB read loop. As in the helia-ui template's useStream, the two clocks
 * are not joined: a packet only replaces the newest-frame slot, and one requestAnimationFrame draws what is there.
 * Frames that arrive while one is still being decoded are skipped, so the picture is always the newest one and React
 * renders once a second, when the statistics window closes.
 */
const WINDOW_MS = 1000;

export interface StreamSnapshot {
  /** Frames drawn per second over the last window. */
  fps: number;
  inferenceMs: number | null;
  regions: number | null;
  /** Capture to host over the last window, for the headline tile. */
  captureToHostMs: number | null;
  /** The latest frame's timings, for the breakdown: it follows every drawn frame. */
  live: LatencyView | null;
  /** The board could not detect faces and blurs the whole frame. */
  fallback: boolean;
  /** A status packet from the board (camera down, model failed). */
  deviceStatus: string | null;
  hasFrame: boolean;
  drawn: number;
  packets: number;
}

const EMPTY: StreamSnapshot = {
  fps: 0,
  inferenceMs: null,
  regions: null,
  captureToHostMs: null,
  live: null,
  fallback: false,
  deviceStatus: null,
  hasFrame: false,
  drawn: 0,
  packets: 0,
};

export interface UseFaceStreamResult {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  snapshot: StreamSnapshot;
  reset: () => void;
}

export function useFaceStream(source: FrameSource): UseFaceStreamResult {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [snapshot, setSnapshot] = useState<StreamSnapshot>(EMPTY);
  const stateRef = useRef({
    latest: null as Packet | null,
    frameId: 0,
    decoding: false,
    generation: 0,
    packets: 0,
    drawn: 0,
    shown: 0,
    windowStart: 0,
    window: new LatencyWindow(),
    smoother: new LatencySmoother(),
    image: null as ImageData | null,
    hasFrame: false,
    fallback: false,
    deviceStatus: null as string | null,
    viewerFps: 0,
  });

  const reset = useCallback(() => {
    const s = stateRef.current;
    s.generation += 1; // a decode still in flight must not draw into the next session
    s.latest = null;
    s.packets = 0;
    s.drawn = 0;
    s.shown = 0;
    s.windowStart = performance.now();
    s.window.reset();
    s.smoother.reset();
    s.hasFrame = false;
    s.fallback = false;
    s.deviceStatus = null;
    s.viewerFps = 0;
    setSnapshot(EMPTY);
  }, []);

  useEffect(() => {
    const s = stateRef.current;
    s.windowStart = performance.now();

    const publish = (extra: Partial<StreamSnapshot>): void => {
      setSnapshot((previous) => ({
        ...previous,
        hasFrame: s.hasFrame,
        fallback: s.fallback,
        deviceStatus: s.deviceStatus,
        drawn: s.drawn,
        packets: s.packets,
        ...extra,
      }));
    };

    const drawn = (packet: Packet): void => {
      s.drawn += 1;
      s.shown += 1;
      s.hasFrame = true;
      s.fallback = (packet.flags & FLAG_FALLBACK) !== 0;
      s.window.add(packet.timingsMs);
      // The tiles are one-second figures. The breakdown follows every drawn frame (one update per frame, which the
      // display rate already caps), smoothed over the last few frames.
      const jpeg = (packet.flags & FLAG_JPEG) !== 0;
      const update: Partial<StreamSnapshot> = {
        live: summarizeLatency(s.smoother.add(packet.timingsMs), jpeg, s.viewerFps),
      };
      const now = performance.now();
      if (now - s.windowStart >= WINDOW_MS) {
        const fps = (s.shown * 1000) / (now - s.windowStart);
        const average = s.window.average();
        s.shown = 0;
        s.windowStart = now;
        s.viewerFps = fps;
        s.window.reset();
        update.fps = fps;
        update.inferenceMs = packet.timingsMs.inference;
        update.regions = packet.regions;
        update.captureToHostMs = average
          ? (summarizeLatency(average, jpeg, fps)?.captureToHostMs ?? null)
          : null;
      }
      publish(update);
    };

    const present = (packet: Packet): void => {
      const canvas = canvasRef.current;
      const context = canvas?.getContext('2d', { alpha: false });
      if (!canvas || !context) return;
      if (canvas.width !== packet.width || canvas.height !== packet.height) {
        canvas.width = packet.width;
        canvas.height = packet.height;
      }
      if (packet.jpeg) {
        if (s.decoding) return;
        s.decoding = true;
        const generation = s.generation;
        createImageBitmap(
          new Blob([packet.payload as BlobPart], { type: 'image/jpeg' }),
        )
          .then((bitmap) => {
            if (generation === s.generation) {
              context.drawImage(bitmap, 0, 0, packet.width, packet.height);
              drawn(packet);
            }
            bitmap.close();
          })
          .catch(() => {
            /* a corrupt frame is skipped; the next one replaces it */
          })
          .finally(() => {
            s.decoding = false;
          });
        return;
      }
      if (
        !s.image ||
        s.image.width !== packet.width ||
        s.image.height !== packet.height
      ) {
        s.image = context.createImageData(packet.width, packet.height);
      }
      rgb565ToRgba(packet.payload, s.image.data);
      context.putImageData(s.image, 0, 0);
      drawn(packet);
    };

    const frame = (): void => {
      s.frameId = 0;
      const packet = s.latest;
      s.latest = null;
      if (packet) present(packet);
    };

    const unsubscribe = source.onFrame((packet) => {
      s.packets += 1;
      const status = statusMessage(packet.flags);
      if (status) {
        if (status !== s.deviceStatus) {
          s.deviceStatus = status;
          publish({});
        }
        return;
      }
      if (s.deviceStatus !== null) {
        s.deviceStatus = null;
        publish({});
      }
      s.latest = packet;
      s.frameId ||= requestAnimationFrame(frame);
    });

    return () => {
      unsubscribe();
      if (s.frameId !== 0) cancelAnimationFrame(s.frameId);
      s.frameId = 0;
      s.latest = null;
    };
  }, [source]);

  return { canvasRef, snapshot, reset };
}
