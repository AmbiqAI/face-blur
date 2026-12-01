// The vendored flasher must be the one VENDORED.md describes, and its chunk must be cache-busted per deploy.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const dir = new URL("../web/vendor/helia-flash/", import.meta.url);
const read = (name) => readFileSync(new URL(name, dir));

test("vendored files match the hashes in VENDORED.md", () => {
  const rows = [...read("VENDORED.md").toString().matchAll(/^\| `([^`]+)` \| `([0-9a-f]{64})` \|$/gm)];
  assert.deepEqual(rows.map((row) => row[1]).sort(), ["chunks/chunk-ZHP422AV.js", "index.js"]);
  for (const [, name, sha] of rows) {
    assert.equal(createHash("sha256").update(read(name)).digest("hex"), sha, name);
  }
});

test("index.js imports the chunk with the ?v=dev stamp", () => {
  const imports = [...read("index.js").toString().matchAll(/from "([^"]+)"/g)].map((m) => m[1]);
  assert.ok(imports.length > 0, "index.js has no imports");
  for (const spec of imports) assert.match(spec, /\?v=dev$/, spec);
});

test("the Apollo330P fixes are present", () => {
  const chunk = read("chunks/chunk-ZHP422AV.js").toString();
  assert.match(chunk, /deviceName\.startsWith\("AP3"\) \? 1073790976/, "boot ROM power-up for AP3* (PWRCTRL 0x4000C000)");
  assert.match(chunk, /await this\.resetAndHalt\(\);\n\s+await this\.prepareTarget\(/, "reset and halt before the algorithm");
  assert.match(chunk, /DHCSR_DBGKEY \| DHCSR_C_DEBUGEN \| DHCSR_C_HALT\);\n\s+await resetSystem\(/, "C_MASKINTS cleared before the reset");
});
