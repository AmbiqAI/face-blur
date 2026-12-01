// Firmware image the page offers (firmware/build-info.json, written by tools/stage_firmware.py) and the checks made
// before it is flashed. No DOM use, so it also runs under Node.
export const FLASH_DEVICE = "AP330MPA-CBR";
export const FLASH_ADDRESS = 0x00410000;
export const MRAM_END = 0x00600000;
export const SERIAL_PREFIX = "FB-";

const VERSION_RE = /^[A-Za-z0-9._-]{1,28}$/;
const IMAGE_RE = /^[A-Za-z0-9._-]+\.bin$/;
const SHA256_RE = /^[0-9a-f]{64}$/;

// Returns the validated build info, or throws an Error saying what is wrong with it.
export function parseBuildInfo(info) {
  if (info === null || typeof info !== "object") throw new Error("build-info.json is not an object");
  const { device, address, image, bytes, sha256, version, built } = info;
  if (device !== FLASH_DEVICE) throw new Error(`firmware is for ${device}, not ${FLASH_DEVICE}`);
  if (address !== FLASH_ADDRESS) throw new Error(`firmware load address ${address} is not 0x00410000`);
  if (typeof image !== "string" || !IMAGE_RE.test(image)) throw new Error("firmware image name is invalid");
  if (!Number.isInteger(bytes) || bytes <= 0 || bytes > MRAM_END - FLASH_ADDRESS) {
    throw new Error("firmware size does not fit the MRAM");
  }
  if (typeof sha256 !== "string" || !SHA256_RE.test(sha256)) throw new Error("firmware SHA-256 is invalid");
  if (typeof version !== "string" || !VERSION_RE.test(version)) throw new Error("firmware version is invalid");
  return { device, address, image, bytes, sha256, version, built: typeof built === "string" ? built : "" };
}

export function toHex(buffer) {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, "0")).join("");
}

// Throws unless `data` (ArrayBuffer) is exactly the image `info` describes. `digest` is crypto.subtle.digest.
export async function verifyImage(info, data, digest) {
  if (data.byteLength !== info.bytes) {
    throw new Error(`firmware download is ${data.byteLength} bytes, expected ${info.bytes}`);
  }
  const hash = toHex(await digest("SHA-256", data));
  if (hash !== info.sha256) throw new Error("firmware download does not match its SHA-256");
}

// The firmware version a board reports in its USB serial number, or null for other firmware.
export function boardVersion(serialNumber) {
  if (typeof serialNumber !== "string" || !serialNumber.startsWith(SERIAL_PREFIX)) return null;
  const version = serialNumber.slice(SERIAL_PREFIX.length);
  return VERSION_RE.test(version) ? version : null;
}
