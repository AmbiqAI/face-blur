import type { Packet } from './protocol.ts';

/*
 * The contract between the app shell and whatever produces frames: the board over WebUSB, or the simulator.
 * Same shape as the helia-ui web-app template's `Source` (support, connect from a click, disconnect, subscribe), with
 * one decoded packet per callback instead of a chunk of samples.
 */
export type SourceId = 'board' | 'simulated';

export interface SourceSupport {
  supported: boolean;
  reason?: string;
}

export interface ConnectInfo {
  /** The USB serial number the board reported ("FB-<firmware version>"), when there is one. */
  boardSerial?: string;
}

export type FrameListener = (packet: Packet) => void;
export type ClosedListener = (error: unknown) => void;

export interface FrameSource {
  readonly id: SourceId;
  readonly label: string;
  /** Synchronous feature detection. Never prompts, never touches the device. */
  support(): SourceSupport;
  /** Acquire the transport and start streaming. Must be called directly from a click handler. */
  connect(): Promise<ConnectInfo>;
  /** Release the transport. Safe to call when already disconnected. */
  disconnect(): Promise<void>;
  onFrame(listener: FrameListener): () => void;
  /** Fires when the stream ends without disconnect() (the board was unplugged, a read failed). */
  onClosed(listener: ClosedListener): () => void;
}

export class Emitter<T> {
  private readonly listeners = new Set<(value: T) => void>();

  add(listener: (value: T) => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  emit(value: T): void {
    for (const listener of this.listeners) listener(value);
  }
}

// A dismissed device chooser: WebUSB's NotFoundError, which helia-flash wraps in its own error.
export function chooserDismissed(error: unknown): boolean {
  const e = error as { name?: unknown; message?: unknown } | null;
  return (
    e?.name === 'NotFoundError' ||
    /No device selected/i.test(typeof e?.message === 'string' ? e.message : '')
  );
}

export function webUsbSupport(): SourceSupport {
  if (typeof navigator === 'undefined' || !('usb' in navigator)) {
    return {
      supported: false,
      reason:
        'This browser does not support WebUSB. Open this page in Chrome or Edge on a desktop computer.',
    };
  }
  if (!window.isSecureContext) {
    return {
      supported: false,
      reason: 'WebUSB needs a secure context: serve over https:// or localhost.',
    };
  }
  return { supported: true };
}
