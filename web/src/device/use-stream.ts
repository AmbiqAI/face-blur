import { useCallback, useEffect, useRef, useState } from 'react';
import type { RefObject } from 'react';

import { LatencyWindow, summarizeLatency, type LatencyView } from './latency.ts';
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
  latency: LatencyView | null;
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
  latency: null,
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
    image: null as ImageData | null,
    hasFrame: false,
    fallback: false,
    deviceStatus: null as string | null,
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
    s.hasFrame = false;
    s.fallback = false;
    s.deviceStatus = null;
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
      if (!s.hasFrame) {
        s.hasFrame = true;
        publish({});
      }
      const fallback = (packet.flags & FLAG_FALLBACK) !== 0;
      if (fallback !== s.fallback) {
        s.fallback = fallback;
        publish({});
      }
      s.window.add(packet.timingsMs);
      const now = performance.now();
      if (now - s.windowStart >= WINDOW_MS) {
        const fps = (s.shown * 1000) / (now - s.windowStart);
        const average = s.window.average();
        s.shown = 0;
        s.windowStart = now;
        s.window.reset();
        publish({
          fps,
          inferenceMs: packet.timingsMs.inference,
          regions: packet.regions,
          latency: average
            ? summarizeLatency(average, (packet.flags & FLAG_JPEG) !== 0, fps)
            : null,
        });
      }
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
