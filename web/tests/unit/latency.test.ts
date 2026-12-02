// The latency breakdown the page shows: window averaging and the stage sums behind the bar and rows.
import assert from "node:assert/strict";
import test from "node:test";

import { TIMING_FIELDS, type TimingsMs } from "../../src/device/protocol.ts";
import { LatencyWindow, SERIAL_STAGES, summarizeLatency } from "../../src/device/latency.ts";

function timings(patch: Partial<TimingsMs> = {}): TimingsMs {
  const base = Object.fromEntries(TIMING_FIELDS.map((k) => [k, 0])) as TimingsMs;
  return {
    ...base,
    captureWait: 8,
    cameraTransfer: 9.5,
    decode: 3.5,
    preprocess: 1.5,
    inference: 73,
    postprocess: 0.5,
    blur: 1,
    pipeline: 81,
    crc: 0.5,
    usbSend: 5.5,
    framePeriod: 80,
    encode: 2.5,
    frameAge: 27,
    ...patch,
  };
}

test("the window averages what it was given and is empty after a reset", () => {
  const window = new LatencyWindow();
  assert.equal(window.average(), null);
  window.add(timings({ inference: 70 }));
  window.add(timings({ inference: 80 }));
  assert.equal(window.average()?.inference, 75);
  window.reset();
  assert.equal(window.average(), null);
});

test("capture to host is frame age + pipeline + USB send", () => {
  const view = summarizeLatency(timings({ framePeriod: 100 }), true, 12.5);
  assert.ok(view);
  assert.equal(view.captureToHostMs, 27 + 81 + 5.5);
  const capture = view.groups.find((g) => g.title === "Capture to host");
  assert.equal(capture?.rows.find((r) => r.label === "Total")?.ms, 113.5);
  assert.match(capture?.rows.at(-1)?.label ?? "", /Viewer interval · 12\.5 fps/);
});

test("the pipeline rows and 'Other' fill the frame period", () => {
  const view = summarizeLatency(timings({ framePeriod: 100 }), true, 0);
  assert.ok(view);
  assert.equal(view.periodMs, 100);
  assert.equal(view.fps, 10);
  const sum = view.segments.reduce((s, segment) => s + segment.ms, 0);
  assert.ok(Math.abs(sum - 100) < 1e-9, `segments sum to ${String(sum)}`);
  const other = view.segments.find((s) => s.label === "Other");
  const serial = SERIAL_STAGES.reduce((s, [key]) => s + timings()[key], 0);
  assert.ok(Math.abs((other?.ms ?? -1) - (100 - serial)) < 1e-9);
  // No viewer-interval row without a measured viewer rate.
  assert.equal(view.groups[2]?.rows.some((r) => r.label.startsWith("Viewer")), false);
});

test("without a frame period the serial stages stand in for it, and 'Other' is never negative", () => {
  const view = summarizeLatency(timings({ framePeriod: 0 }), true, 0);
  assert.ok(view);
  const serial = SERIAL_STAGES.reduce((s, [key]) => s + timings()[key], 0);
  assert.equal(view.periodMs, serial);
  const tooShort = summarizeLatency(timings({ framePeriod: 10 }), true, 0);
  assert.equal(tooShort?.segments.find((s) => s.label === "Other")?.ms, 0);
});

test("nothing to show without any timing", () => {
  const empty = Object.fromEntries(TIMING_FIELDS.map((k) => [k, 0])) as TimingsMs;
  assert.equal(summarizeLatency(empty, true, 10), null);
});

test("optional stages are left out when they are zero, and the labels follow the frame type", () => {
  const jpeg = summarizeLatency(timings({ downsample: 0, encode: 0 }), true, 0);
  const pixel = summarizeLatency(timings({ downsample: 2 }), false, 0);
  assert.ok(jpeg && pixel);
  const labels = (view: typeof jpeg) => view.segments.map((s) => s.label);
  assert.equal(labels(jpeg).includes("Re-encode"), false);
  assert.equal(labels(jpeg).includes("USB downsample"), false);
  assert.ok(labels(jpeg).includes("Entropy decode"));
  assert.ok(labels(pixel).includes("JPEG decode"));
  assert.ok(labels(pixel).includes("USB downsample"));
});
