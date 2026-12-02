import assert from "node:assert/strict";
import test from "node:test";
import { readFileSync } from "node:fs";

import {
  FLAG_CAMERA_DOWN,
  FLAG_JPEG,
  MAX_JPEG_BYTES,
  FLAG_MODEL_FAILED,
  FaceBlurSession,
  FrameParser,
  HEADER_BYTES,
  MAX_PAYLOAD_BYTES,
  TIMING_FIELDS,
  WIRE_MAGIC,
  crc32,
  findVendorInterface,
  rgb565ToRgba,
  statusMessage,
} from "../../src/device/protocol.ts";

function packet({
  width = 2,
  height = 1,
  payload = Uint8Array.of(0, 0xf8, 0xe0, 7),
  crc,
  size,
  flags = 0,
}: { width?: number; height?: number; payload?: Uint8Array; crc?: number; size?: number; flags?: number } = {}) {
  const out = new Uint8Array(HEADER_BYTES + payload.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, WIRE_MAGIC, true);
  view.setUint16(4, width, true);
  view.setUint16(6, height, true);
  view.setUint32(8, 7, true);
  view.setUint32(12, size ?? payload.length, true);
  view.setUint32(16, crc ?? crc32(payload), true);
  view.setUint16(20, 2174, true);
  view.setUint8(22, 2);
  view.setUint8(23, flags);
  TIMING_FIELDS.forEach((_, i) => view.setUint32(24 + 4 * i, 1000 * (i + 1) + 500, true));
  out.set(payload, HEADER_BYTES);
  return out;
}

test("crc32 matches the standard check value", () => {
  assert.equal(crc32(new TextEncoder().encode("123456789")), 0xcbf43926);
});

test("parses a complete frame", () => {
  const [frame, ...rest] = new FrameParser().feed(packet());
  assert.equal(rest.length, 0);
  assert.equal(frame.width, 2);
  assert.equal(frame.sequence, 7);
  assert.equal(frame.deviceFps, 21.74);
  assert.equal(frame.regions, 2);
  assert.equal(HEADER_BYTES, 24 + 4 * TIMING_FIELDS.length);
  TIMING_FIELDS.forEach((name, i) => assert.equal(frame.timingsMs[name], i + 1.5, name));
  assert.equal(frame.timingsMs.inference, 5.5);
  assert.equal(frame.timingsMs.usbSend, 11.5);
  assert.equal(frame.timingsMs.encode, 13.5);
  assert.equal(frame.timingsMs.frameAge, 14.5);
  assert.equal(frame.jpeg, false);
});

test("parses a JPEG frame and checks its bounds and markers", () => {
  const jpeg = new Uint8Array(readFileSync(new URL("../../../tests/fixtures/camera/ov5640_0.jpg", import.meta.url)));
  const [frame] = new FrameParser().feed(packet({ width: 320, height: 240, payload: jpeg, flags: FLAG_JPEG }));
  assert.equal(frame.jpeg, true);
  assert.deepEqual([...frame.payload], [...jpeg]);
  const noMarkers = new FrameParser();
  assert.deepEqual(noMarkers.feed(packet({ width: 320, height: 240, payload: new Uint8Array(64), flags: FLAG_JPEG })), []);
  assert.equal(noMarkers.crcErrors, 1);
  const big = new Uint8Array(MAX_JPEG_BYTES + 2);
  big.set([0xff, 0xd8]);
  big.set([0xff, 0xd9], big.length - 2);
  const oversized = new FrameParser();
  const bigPacket = packet({ width: 320, height: 240, payload: big, flags: FLAG_JPEG });
  for (let i = 0; i < bigPacket.length; i += 16384) assert.deepEqual(oversized.feed(bigPacket.subarray(i, i + 16384)), []);
  assert.ok(oversized.resyncs >= 1);
  assert.deepEqual(new FrameParser().feed(packet({ width: 320, height: 240, payload: new Uint8Array(0), crc: 0, flags: FLAG_JPEG })), []);
});

test("rejects the old FBV2 header", () => {
  const data = packet();
  new DataView(data.buffer).setUint32(0, 0x32564246, true);
  const parser = new FrameParser();
  assert.deepEqual(parser.feed(data), []);
  assert.ok(parser.resyncs >= 1);
});

test("keeps all-ones timings without overflow", () => {
  const data = packet();
  const view = new DataView(data.buffer);
  TIMING_FIELDS.forEach((_, i) => view.setUint32(24 + 4 * i, 0xffffffff, true));
  const [frame] = new FrameParser().feed(data);
  assert.equal(frame.timingsMs.framePeriod, 0xffffffff / 1000);
});

test("reassembles a frame split across reads", () => {
  const data = packet();
  const parser = new FrameParser();
  assert.deepEqual(parser.feed(data.subarray(0, 3)), []);
  assert.deepEqual(parser.feed(data.subarray(3, 20)), []);
  assert.equal(parser.feed(data.subarray(20)).length, 1);
});

test("resynchronizes after garbage", () => {
  const parser = new FrameParser();
  const data = packet();
  const noisy = new Uint8Array(5 + data.length);
  noisy.set(data, 5);
  noisy.fill(0x55, 0, 5);
  assert.equal(parser.feed(noisy).length, 1);
  assert.equal(parser.resyncs, 5);
});

test("rejects a bad CRC, then recovers", () => {
  const parser = new FrameParser();
  assert.deepEqual(parser.feed(packet({ crc: 1 })), []);
  assert.equal(parser.crcErrors, 1);
  assert.equal(parser.feed(packet()).length, 1);
});

test("skips oversized and inconsistent headers", () => {
  const oversized = new FrameParser();
  assert.deepEqual(oversized.feed(packet({ payload: new Uint8Array(0), size: MAX_PAYLOAD_BYTES + 2 })), []);
  assert.ok(oversized.resyncs >= 1);
  const inconsistent = new FrameParser();
  assert.deepEqual(inconsistent.feed(packet({ width: 3, height: 3 })), []);
  assert.ok(inconsistent.resyncs >= 1);
});

test("accepts the largest frame and never overruns on a stream of garbage", () => {
  const parser = new FrameParser();
  const big = packet({ width: 320, height: 240, payload: new Uint8Array(MAX_PAYLOAD_BYTES) });
  let frames = 0;
  for (let i = 0; i < big.length; i += 16384) frames += parser.feed(big.subarray(i, i + 16384)).length;
  assert.equal(frames, 1);
  for (let i = 0; i < 20; i += 1) parser.feed(new Uint8Array(65536).fill(0xaa));
  assert.ok(parser.length < 4);
  assert.throws(() => parser.feed(new Uint8Array(65537)), RangeError);
});

test("reports status packets", () => {
  const [status] = new FrameParser().feed(packet({ width: 0, height: 0, payload: new Uint8Array(0), crc: 0, flags: FLAG_CAMERA_DOWN }));
  assert.equal(status.payload.length, 0);
  assert.match(statusMessage(status.flags) ?? "", /Camera unavailable/);
  assert.match(statusMessage(FLAG_MODEL_FAILED) ?? "", /model failed/);
  assert.equal(statusMessage(0), null);
});

test("converts RGB565 and validates the buffer size", () => {
  const rgba = new Uint8ClampedArray(8);
  rgb565ToRgba(Uint8Array.of(0x00, 0xf8, 0x1f, 0x00), rgba);
  assert.deepEqual([...rgba], [255, 0, 0, 255, 0, 0, 255, 255]);
  assert.throws(() => rgb565ToRgba(new Uint8Array(4), new Uint8ClampedArray(4)), RangeError);
});

test("finds the vendor interface or returns null", () => {
  const device = {
    configuration: {
      interfaces: [
        { interfaceNumber: 0, alternates: [{ interfaceClass: 2, endpoints: [] }] },
        { interfaceNumber: 2, alternates: [{ interfaceClass: 0xff, alternateSetting: 0, endpoints: [{ direction: "in", endpointNumber: 3 }] }] },
      ],
    },
  };
  assert.deepEqual(findVendorInterface(device as unknown as USBDevice), { interfaceNumber: 2, alternateSetting: 0, endpointIn: 3 });
  assert.equal(findVendorInterface({ configuration: { interfaces: [] } } as unknown as USBDevice), null);
  assert.equal(findVendorInterface({} as unknown as USBDevice), null);
});

function fakeDevice({ claimFails = false, transferIn }: { claimFails?: boolean; transferIn?: () => Promise<unknown> } = {}) {
  const calls: string[] = [];
  return {
    calls,
    configuration: {
      interfaces: [{ interfaceNumber: 1, alternates: [{ interfaceClass: 0xff, endpoints: [{ direction: "in", endpointNumber: 2 }] }] }],
    },
    async open() { calls.push("open"); },
    async close() { calls.push("close"); },
    async claimInterface() { if (claimFails) throw new Error("busy"); calls.push("claim"); },
    async releaseInterface() { calls.push("release"); },
    async controlTransferOut(setup: { value: number }) { calls.push(`line:${setup.value}`); },
    transferIn: transferIn ?? (() => new Promise(() => {})),
  };
}

test("close finishes even when a pending read never settles", async () => {
  const device = fakeDevice();
  const session = new FaceBlurSession(device as unknown as USBDevice);
  await session.open();
  await session.close();
  assert.deepEqual(device.calls, ["open", "claim", "line:1", "line:0", "release", "close"]);
  assert.equal(session.running, false);
});

test("a busy board reports a clear error and closes the device", async () => {
  const device = fakeDevice({ claimFails: true });
  await assert.rejects(new FaceBlurSession(device as unknown as USBDevice).open(), /in use by another viewer/);
  assert.ok(device.calls.includes("close"));
});

test("a transfer failure ends the session and reports it", async () => {
  const device = fakeDevice({ transferIn: async () => { throw new Error("gone"); } });
  const closed = new Promise<unknown>((resolve) => {
    new FaceBlurSession(device as unknown as USBDevice, { onClosed: resolve }).open();
  });
  assert.equal((await closed as Error).message, "gone");
});
