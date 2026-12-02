// The vendored flasher must be the one VENDORED.md describes, and its chunk must be cache-busted per deploy.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";

const dir = new URL("../../public/vendor/helia-flash/", import.meta.url);
const read = (name: string) => readFileSync(new URL(name, dir));
const imports = () => [...read("index.js").toString().matchAll(/from "([^"]+)"/g)].map((m) => m[1]);
const chunks = () => readdirSync(new URL("chunks/", dir)).filter((name) => name.endsWith(".js"));

test("vendored files match the hashes in VENDORED.md", () => {
  const rows = [...read("VENDORED.md").toString().matchAll(/^\| `([^`]+)` \| `([0-9a-f]{64})` \|$/gm)];
  const expected = ["index.js", ...chunks().map((name) => `chunks/${name}`)].sort();
  assert.deepEqual(rows.map((row) => row[1]).sort(), expected);
  for (const [, name, sha] of rows) {
    assert.equal(createHash("sha256").update(read(name)).digest("hex"), sha, name);
  }
});

test("index.js imports the one vendored chunk with the ?v=dev stamp", () => {
  const specs = imports();
  assert.equal(chunks().length, 1, "exactly one chunk is vendored");
  assert.deepEqual(specs, [`./chunks/${chunks()[0]}?v=dev`]);
});

test("the Apollo330P fixes are present", () => {
  const chunk = read(`chunks/${chunks()[0]}`).toString();
  assert.match(chunk, /\/\^AP330\/\.test\(deviceName\) \|\| \/\^AP510\.LA\/\.test\(deviceName\)/, "AP330 / 510L family");
  assert.match(chunk, /if \(isApollo330Family\(deviceName\)\) return 1073790976;/, "PWRCTRL 0x4000C000 for the 330 family");
  assert.match(chunk, /if \(isApollo330Family\(plan\.device\.name\)\) await this\.resetToBootRom\(\);/, "reset to boot ROM");
  assert.match(chunk, /DHCSR_DBGKEY \| DHCSR_C_DEBUGEN \| DHCSR_C_HALT\);\n\s+await resetSystem\(/, "C_MASKINTS cleared before the reset");
});
