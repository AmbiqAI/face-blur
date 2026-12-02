// WebUSB session and stream parser for the nsx-face-blur app. No DOM use, so it also runs under Node.
export const USB_VENDOR_ID = 0xcafe;
export const USB_PRODUCT_ID = 0x4013;
export const WIRE_MAGIC = 0x33564246; // "FBV3"
export const HEADER_BYTES = 80;
// Per-stage timings (u32 microseconds) after the 24-byte identity part of the header, in wire order.
export const TIMING_FIELDS = [
  'captureWait',
  'cameraTransfer',
  'decode',
  'preprocess',
  'inference',
  'postprocess',
  'blur',
  'pipeline',
  'downsample',
  'crc',
  'usbSend',
  'framePeriod',
  'encode',
  'frameAge',
] as const;
export type TimingName = (typeof TIMING_FIELDS)[number];
export type TimingsMs = Record<TimingName, number>;

export const MAX_PAYLOAD_BYTES = 320 * 240 * 2;
export const MAX_JPEG_BYTES = 64 * 1024;
export const FLAG_FALLBACK = 0x01;
export const FLAG_JPEG = 0x02;
export const FLAG_CAMERA_DOWN = 0x40;
export const FLAG_MODEL_FAILED = 0x80;

const USB_SET_CONTROL_LINE_STATE = 0x22;
const TRANSFER_BYTES = 65536;
const CLOSE_WAIT_MS = 500;
const MAX_BUFFERED_BYTES = MAX_PAYLOAD_BYTES + HEADER_BYTES + TRANSFER_BYTES;

const CRC_TABLE = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

export function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) {
    crc = (CRC_TABLE[(crc ^ (bytes[i] ?? 0)) & 0xff] ?? 0) ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export interface Packet {
  width: number;
  height: number;
  sequence: number;
  payload: Uint8Array;
  deviceFps: number;
  regions: number;
  flags: number;
  jpeg: boolean;
  timingsMs: TimingsMs;
}

// Reassembles packets from USB reads, resynchronizing on the magic and rejecting bad CRCs.
export class FrameParser {
  buffer = new Uint8Array(MAX_BUFFERED_BYTES);
  length = 0;
  crcErrors = 0;
  resyncs = 0;

  feed(data: Uint8Array): Packet[] {
    if (data.length > TRANSFER_BYTES) {
      throw new RangeError("USB read larger than the parser's transfer size");
    }
    if (this.length + data.length > this.buffer.length) {
      this.length = 0;
      this.resyncs += 1;
    }
    this.buffer.set(data, this.length);
    this.length += data.length;
    const packets: Packet[] = [];
    let offset = 0;
    while (this.length - offset >= 4) {
      const view = new DataView(
        this.buffer.buffer,
        offset,
        this.length - offset,
      );
      if (view.getUint32(0, true) !== WIRE_MAGIC) {
        offset += 1;
        this.resyncs += 1;
        continue;
      }
      if (view.byteLength < HEADER_BYTES) break;
      const width = view.getUint16(4, true);
      const height = view.getUint16(6, true);
      const size = view.getUint32(12, true);
      const jpeg = (view.getUint8(23) & FLAG_JPEG) !== 0;
      const sizeOk = jpeg
        ? size >= 4 && size <= MAX_JPEG_BYTES && width > 0 && height > 0
        : size <= MAX_PAYLOAD_BYTES &&
          (size === 0 || size === width * height * 2);
      if (!sizeOk) {
        offset += 4;
        this.resyncs += 1;
        continue;
      }
      if (view.byteLength < HEADER_BYTES + size) break;
      const payload = this.buffer.slice(
        offset + HEADER_BYTES,
        offset + HEADER_BYTES + size,
      );
      offset += HEADER_BYTES + size;
      if (size !== 0 && crc32(payload) !== view.getUint32(16, true)) {
        this.crcErrors += 1;
        continue;
      }
      if (
        jpeg &&
        !(
          payload[0] === 0xff &&
          payload[1] === 0xd8 &&
          payload[size - 2] === 0xff &&
          payload[size - 1] === 0xd9
        )
      ) {
        this.crcErrors += 1;
        continue;
      }
      const timingsMs = {} as TimingsMs;
      TIMING_FIELDS.forEach((name, i) => {
        timingsMs[name] = view.getUint32(24 + 4 * i, true) / 1000;
      });
      packets.push({
        width,
        height,
        sequence: view.getUint32(8, true),
        payload,
        deviceFps: view.getUint16(20, true) / 100,
        regions: view.getUint8(22),
        flags: view.getUint8(23),
        jpeg,
        timingsMs,
      });
    }
    this.buffer.copyWithin(0, offset, this.length);
    this.length -= offset;
    return packets;
  }
}

export function statusMessage(flags: number): string | null {
  if (flags & FLAG_MODEL_FAILED) {
    return 'The model failed its check, so no frames will be sent.';
  }
  if (flags & FLAG_CAMERA_DOWN) {
    return 'Camera unavailable. Retrying every 10 seconds.';
  }
  return null;
}

// Fills `rgba` (width * height * 4 bytes) from little-endian RGB565.
export function rgb565ToRgba(
  payload: Uint8Array,
  rgba: Uint8ClampedArray,
): void {
  if (rgba.length !== payload.length * 2) {
    throw new RangeError('RGBA buffer size does not match the frame');
  }
  for (let i = 0, o = 0; i < payload.length; i += 2, o += 4) {
    const v = (payload[i] ?? 0) | ((payload[i + 1] ?? 0) << 8);
    rgba[o] = (((v >> 11) * 255) / 31) | 0;
    rgba[o + 1] = ((((v >> 5) & 0x3f) * 255) / 63) | 0;
    rgba[o + 2] = (((v & 0x1f) * 255) / 31) | 0;
    rgba[o + 3] = 255;
  }
}

export interface VendorInterface {
  interfaceNumber: number;
  alternateSetting: number;
  endpointIn: number;
}

export function findVendorInterface(
  device: Pick<USBDevice, 'configuration'>,
): VendorInterface | null {
  for (const iface of device.configuration?.interfaces ?? []) {
    for (const alternate of iface.alternates) {
      if (alternate.interfaceClass !== 0xff) continue;
      const endpointIn = alternate.endpoints.find(
        (e) => e.direction === 'in',
      )?.endpointNumber;
      if (endpointIn !== undefined) {
        return {
          interfaceNumber: iface.interfaceNumber,
          alternateSetting: alternate.alternateSetting || 0,
          endpointIn,
        };
      }
    }
  }
  return null;
}

export interface SessionHandlers {
  onPacket?: (packet: Packet) => void;
  onClosed?: (error: unknown) => void;
}

export class FaceBlurSession {
  readonly device: USBDevice;
  readonly parser = new FrameParser();
  running = false;
  descriptor: VendorInterface | null = null;
  loop: Promise<void> | undefined;
  private readonly onPacket: (packet: Packet) => void;
  private readonly onClosed: (error: unknown) => void;

  constructor(device: USBDevice, handlers: SessionHandlers = {}) {
    this.device = device;
    this.onPacket = handlers.onPacket ?? (() => undefined);
    this.onClosed = handlers.onClosed ?? (() => undefined);
  }

  async open(): Promise<void> {
    await this.device.open();
    if (!this.device.configuration) await this.device.selectConfiguration(1);
    const descriptor = findVendorInterface(this.device);
    if (!descriptor) {
      await this.device.close();
      throw new Error('This device has no video stream interface.');
    }
    try {
      await this.device.claimInterface(descriptor.interfaceNumber);
    } catch (cause) {
      await this.device.close().catch(() => undefined);
      throw new Error(
        'The board is in use by another viewer. Close it and try again.',
        { cause },
      );
    }
    this.descriptor = descriptor;
    await this.setStreaming(true);
    this.running = true;
    this.loop = this.readLoop();
  }

  private async setStreaming(on: boolean): Promise<void> {
    if (!this.descriptor) return;
    await this.device.controlTransferOut({
      requestType: 'class',
      recipient: 'interface',
      request: USB_SET_CONTROL_LINE_STATE,
      value: on ? 1 : 0,
      index: this.descriptor.interfaceNumber,
    });
  }

  private async readLoop(): Promise<void> {
    const descriptor = this.descriptor;
    if (!descriptor) return;
    let failure: unknown = null;
    while (this.running) {
      try {
        const result = await this.device.transferIn(
          descriptor.endpointIn,
          TRANSFER_BYTES,
        );
        if (result.status === 'stall') {
          await this.device.clearHalt('in', descriptor.endpointIn);
          continue;
        }
        if (!result.data || result.data.byteLength === 0) continue;
        const bytes = new Uint8Array(
          result.data.buffer,
          result.data.byteOffset,
          result.data.byteLength,
        );
        for (const packet of this.parser.feed(bytes)) this.onPacket(packet);
      } catch (error) {
        failure = error;
        break;
      }
    }
    this.running = false;
    this.onClosed(failure);
  }

  async close(): Promise<void> {
    const wasRunning = this.running;
    this.running = false;
    if (this.descriptor) {
      await this.setStreaming(false).catch(() => undefined);
      await this.device
        .releaseInterface(this.descriptor.interfaceNumber)
        .catch(() => undefined);
    }
    await this.device.close().catch(() => undefined);
    // A read cancelled by the close may never settle on some backends.
    if (wasRunning) {
      await Promise.race([
        this.loop?.catch(() => undefined),
        new Promise((resolve) => setTimeout(resolve, CLOSE_WAIT_MS)),
      ]);
    }
  }
}
