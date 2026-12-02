import { useCallback, useEffect, useState } from 'react';

import { parseBuildInfo, verifyImage, type BuildInfo } from './firmware.ts';
import { chooserDismissed } from './source.ts';

const BASE = import.meta.env.BASE_URL;

// The pieces of the vendored helia-flash build this page uses (public/vendor/helia-flash/index.js).
interface FlashEvent {
  type: string;
  stage?: string;
  percent?: number;
}
interface FlashSession {
  connectAndFlash(prepared: unknown): Promise<{ bytesProgrammed: number }>;
  disconnect?: () => Promise<void>;
}
interface HeliaFlash {
  prepareFlash(options: unknown): Promise<unknown>;
  HeliaFlashSession: new (options: {
    onEvent: (event: FlashEvent) => void;
  }) => FlashSession;
}

export type FlashTone = '' | 'ok' | 'error';
export interface FlashState {
  firmware: BuildInfo | null;
  flashing: boolean;
  progress: number;
  status: string;
  tone: FlashTone;
}

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export interface UseFlashResult extends FlashState {
  /** Flash the offered image. `beforeFlash` runs once the image is verified, e.g. to end a video session. */
  flash: (beforeFlash: () => Promise<void>) => Promise<void>;
  /** WebUSB is unavailable, so flashing cannot work. */
  unsupported: string | null;
}

export function useFlash(unsupported: string | null): UseFlashResult {
  const [state, setState] = useState<FlashState>({
    firmware: null,
    flashing: false,
    progress: 0,
    status: '',
    tone: '',
  });

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const response = await fetch(`${BASE}firmware/build-info.json`, {
          cache: 'no-store',
          signal: controller.signal,
        });
        if (!response.ok) {
          throw new Error(`no firmware on this server (HTTP ${String(response.status)})`);
        }
        const firmware = parseBuildInfo(await response.json());
        setState((s) => ({ ...s, firmware }));
      } catch (error) {
        if (controller.signal.aborted) return;
        setState((s) => ({
          ...s,
          firmware: null,
          status: `Firmware unavailable: ${messageOf(error)}.`,
          tone: 'error',
        }));
      }
    })();
    return () => {
      controller.abort();
    };
  }, []);

  const flash = useCallback(
    async (beforeFlash: () => Promise<void>) => {
      const firmware = state.firmware;
      if (state.flashing || !firmware) return;
      const set = (patch: Partial<FlashState>): void => {
        setState((s) => ({ ...s, ...patch }));
      };
      set({ flashing: true, progress: 0, tone: '', status: 'Downloading the firmware…' });
      try {
        const response = await fetch(`${BASE}firmware/${firmware.image}`, { cache: 'no-store' });
        if (!response.ok) {
          throw new Error(`firmware download failed (HTTP ${String(response.status)})`);
        }
        const data = await response.arrayBuffer();
        await verifyImage(firmware, data, (alg, bytes) => crypto.subtle.digest(alg, bytes));
        set({ status: 'Loading the flasher…' });
        // An unhashed file in public/: the Pages workflow stamps ?v=dev with the commit so browsers fetch a fresh one.
        const flasher = (await import(
          /* @vite-ignore */ `${BASE}vendor/helia-flash/index.js?v=dev`
        )) as HeliaFlash;
        const prepared = await flasher.prepareFlash({
          device: firmware.device,
          images: [{ name: firmware.image, format: 'bin', data, address: firmware.address }],
          runAfter: true,
        });
        // The board restarts after flashing, which ends any video session.
        await beforeFlash();
        const session = new flasher.HeliaFlashSession({
          onEvent(event) {
            if (event.type !== 'progress') return;
            const percent = Number.isFinite(event.percent) ? Math.max(0, Math.min(100, event.percent ?? 0)) : undefined;
            set({
              ...(percent === undefined ? {} : { progress: percent }),
              status: `${event.stage ?? 'Flashing'} ${String(Math.round(event.percent ?? 0))}%`,
            });
          },
        });
        try {
          const result = await session.connectAndFlash(prepared);
          set({
            progress: 100,
            tone: 'ok',
            status: `Flashed and verified ${String(result.bytesProgrammed)} bytes. The board restarts; connect to start the video.`,
          });
        } finally {
          await session.disconnect?.().catch(() => undefined);
        }
      } catch (error) {
        set(
          chooserDismissed(error)
            ? { status: 'No J-Link was chosen.', tone: '' }
            : { status: `Flashing failed: ${messageOf(error)}`, tone: 'error' },
        );
      } finally {
        set({ flashing: false });
      }
    },
    [state.firmware, state.flashing],
  );

  return { ...state, flash, unsupported };
}
