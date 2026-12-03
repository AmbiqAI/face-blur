// The checks the web page makes before flashing (web/firmware.js).
import assert from "node:assert/strict";
import { createHash, webcrypto } from "node:crypto";
import test from "node:test";

import { boardVersion, parseBuildInfo, verifyImage } from "../../src/device/firmware.ts";

const image = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer;
const good = {
  board: "apollo330mP_evb",
  device: "AP330MPA-CBR",
  address: 0x00410000,
  image: "face-blur-apollo330mP_evb.bin",
  bytes: 8,
  sha256: createHash("sha256").update(new Uint8Array(image)).digest("hex"),
  version: "129b624b9c43",
  built: "2026-12-01T00:00:00Z",
};
const digest = (alg: string, data: ArrayBuffer) => webcrypto.subtle.digest(alg, data);

test("a valid build info is accepted", () => {
  assert.equal(parseBuildInfo(good).version, "129b624b9c43");
});

test("build info for another part, address, size or name is refused", () => {
  const bad = [
    null,
    "text",
    { ...good, device: "AP510NFA-CBR" },
    { ...good, address: 0x00400000 },
    { ...good, address: "0x00410000" },
    { ...good, bytes: 0 },
    { ...good, bytes: 0x00600000 - 0x00410000 + 1 },
    { ...good, bytes: 1.5 },
    { ...good, image: "../secret.bin" },
    { ...good, image: "firmware.hex" },
    { ...good, sha256: "ABC" },
    { ...good, sha256: good.sha256.toUpperCase() },
    { ...good, version: "" },
    { ...good, version: "a b" },
    { ...good, version: "x".repeat(29) },
  ];
  for (const info of bad) assert.throws(() => parseBuildInfo(info), Error, JSON.stringify(info));
});

test("the download must match the size and SHA-256", async () => {
  await verifyImage(parseBuildInfo(good), image, digest);
  await assert.rejects(verifyImage(parseBuildInfo(good), image.slice(0, 7), digest), /bytes/);
  const flipped = new Uint8Array(image.slice(0));
  flipped[3] ^= 1;
  await assert.rejects(verifyImage(parseBuildInfo(good), flipped.buffer, digest), /SHA-256/);
});

test("the board's firmware version comes from its USB serial number", () => {
  assert.equal(boardVersion("FB-129b624b9c43-dirty"), "129b624b9c43-dirty");
  assert.equal(boardVersion("NSXFB0001"), null);
  assert.equal(boardVersion("FB-"), null);
  assert.equal(boardVersion("FB-a b"), null);
  assert.equal(boardVersion(undefined), null);
});
