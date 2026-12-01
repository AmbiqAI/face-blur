import {
  FLAG_FALLBACK,
  FLAG_JPEG,
  FaceBlurSession,
  USB_PRODUCT_ID,
  USB_VENDOR_ID,
  rgb565ToRgba,
  statusMessage,
} from "./face_blur_device.js?v=dev";
import { boardVersion, parseBuildInfo, verifyImage } from "./firmware.js?v=dev";

const button = document.querySelector("#connect");
const canvas = document.querySelector("#frame");
const empty = document.querySelector("#empty");
const notice = document.querySelector("#notice");
const fields = {
  fps: document.querySelector("#fps"),
  inference: document.querySelector("#inference"),
  regions: document.querySelector("#regions"),
  latency: document.querySelector("#latency"),
};
const context = canvas.getContext("2d", { alpha: false });
const latencyBar = document.querySelector("#latency-bar");
const latencyRows = document.querySelector("#latency-rows");

// Serial stages add up to the frame period; parallel ones overlap it. Labels follow the frame type:
// JPEG frames are blurred in the DCT domain (entropy decode, coefficient blur, re-encode).
const SERIAL_STAGES = [
  ["captureWait", "Camera wait", "Camera wait", "#8b8b84"],
  ["decode", "JPEG decode", "Entropy decode", "#e0a030"],
  ["preprocess", "Input prep", "Input prep", "#c66bd6"],
  ["inference", "Inference", "Inference", "#1f6feb"],
  ["postprocess", "Post-process", "Post-process", "#20a39e"],
  ["blur", "Blur", "DCT blur", "#d9534f"],
  ["encode", "Re-encode", "Re-encode", "#5b6abf"],
  ["downsample", "USB downsample", "USB downsample", "#7aa33a"],
  ["crc", "CRC32", "CRC32", "#a07850"],
];
const PARALLEL_STAGES = [
  ["cameraTransfer", "Camera SPI (DMA)"],
  ["usbSend", "USB send"],
];
const OTHER_COLOR = "#cfcfc8";
let latencySum = null;
let latencyCount = 0;
let latencyJpeg = false;
let decoding = false;
let viewerFps = 0;

function resetLatency() {
  latencySum = null;
  latencyCount = 0;
  latencyBar.replaceChildren();
  const placeholder = document.createElement("p");
  placeholder.className = "placeholder";
  placeholder.textContent = "Waiting for frames.";
  latencyRows.replaceChildren(placeholder);
}

function accumulateLatency(timingsMs) {
  latencySum ??= Object.fromEntries(Object.keys(timingsMs).map((k) => [k, 0]));
  for (const [key, value] of Object.entries(timingsMs)) latencySum[key] += value;
  latencyCount += 1;
}

function cell(cls, text = "") {
  const el = document.createElement("span");
  el.className = cls;
  el.textContent = text;
  return el;
}

function row(label, ms, share, { color, cls } = {}) {
  const el = document.createElement("div");
  el.className = cls ? `row ${cls}` : "row";
  const swatch = cell("swatch");
  if (color) swatch.style.background = color;
  el.append(swatch, cell("name", label), cell("ms", ms.toFixed(1)), cell("pct", share === null ? "" : `${share.toFixed(0)}%`));
  el.title = label;
  return el;
}

function group(text) {
  const el = document.createElement("div");
  el.className = "group";
  el.textContent = text;
  return el;
}

function renderLatency() {
  if (!latencySum || latencyCount === 0) return;
  const avg = Object.fromEntries(Object.entries(latencySum).map(([k, v]) => [k, v / latencyCount]));
  // The first frame after a connect has no previous frame to time against.
  const period = avg.framePeriod > 0 ? avg.framePeriod : SERIAL_STAGES.reduce((s, [k]) => s + (avg[k] ?? 0), 0);
  if (!(period > 0)) return;
  const serial = SERIAL_STAGES.reduce((s, [k]) => s + (avg[k] ?? 0), 0);
  const other = Math.max(0, period - serial);
  const rows = [group("Pipeline")];
  const segments = [];
  for (const [key, pixelLabel, jpegLabel, color] of SERIAL_STAGES) {
    if ((key === "downsample" || key === "encode") && !(avg[key] > 0)) continue;
    const label = latencyJpeg ? jpegLabel : pixelLabel;
    rows.push(row(label, avg[key], 100 * avg[key] / period, { color }));
    segments.push([avg[key], color, label]);
  }
  rows.push(row("Other (loop, USB pump)", other, 100 * other / period, { color: OTHER_COLOR }));
  segments.push([other, OTHER_COLOR, "Other"]);
  rows.push(row(`Frame period · ${(1000 / period).toFixed(1)} fps`, period, 100, { cls: "total" }));
  rows.push(group("In parallel"));
  for (const [key, label] of PARALLEL_STAGES) rows.push(row(label, avg[key], null, { cls: "parallel" }));
  // Capture to host: how old a frame is when it reaches this page (before the browser decodes it).
  const latency = (avg.frameAge ?? 0) + avg.pipeline + avg.usbSend;
  rows.push(group("Capture to host"));
  rows.push(row("Camera frame age", avg.frameAge ?? 0, null, { cls: "parallel" }));
  rows.push(row("Pipeline (decode to encode)", avg.pipeline, null, { cls: "parallel" }));
  rows.push(row("USB send", avg.usbSend, null, { cls: "parallel" }));
  rows.push(row("Total", latency, null, { cls: "total" }));
  fields.latency.textContent = `${latency.toFixed(0)} ms`;
  if (viewerFps > 0) rows.push(row(`Viewer interval · ${viewerFps.toFixed(1)} fps`, 1000 / viewerFps, null, { cls: "parallel" }));
  latencyRows.replaceChildren(...rows);
  latencyBar.replaceChildren(...segments.map(([ms, color, label]) => {
    const span = document.createElement("span");
    span.style.width = `${100 * ms / period}%`;
    span.style.background = color;
    span.title = `${label} ${ms.toFixed(1)} ms`;
    return span;
  }));
  latencySum = null;
  latencyCount = 0;
}

let session = null;
let versionNotice = null;
let image = null;
let shown = 0;
let windowStart = performance.now();

function setNotice(text, tone = "") {
  notice.textContent = text ?? "";
  notice.dataset.tone = tone;
  notice.hidden = !text;
}

function setConnected(connected) {
  button.textContent = connected ? "Disconnect" : "Connect";
  button.disabled = false;
  if (!connected) {
    empty.hidden = false;
    canvas.hidden = true;
    for (const field of Object.values(fields)) field.textContent = "–";
    resetLatency();
  }
}

function show(source, width, height) {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  context.drawImage(source, 0, 0, width, height);
}

function present(packet) {
  if (packet.jpeg) {
    // One decode at a time keeps frames in order; frames arriving meanwhile are skipped.
    if (decoding) return false;
    decoding = true;
    createImageBitmap(new Blob([packet.payload], { type: "image/jpeg" }))
      .then((bitmap) => {
        if (session) show(bitmap, packet.width, packet.height);
        bitmap.close();
      })
      .catch(() => setNotice("A frame could not be decoded.", "warn"))
      .finally(() => {
        decoding = false;
      });
    return true;
  }
  if (!image || image.width !== packet.width || image.height !== packet.height) {
    canvas.width = packet.width;
    canvas.height = packet.height;
    image = context.createImageData(packet.width, packet.height);
  }
  rgb565ToRgba(packet.payload, image.data);
  context.putImageData(image, 0, 0);
  return true;
}

function draw(packet) {
  const status = statusMessage(packet.flags);
  if (status) {
    setNotice(status, "error");
    return;
  }
  if (!present(packet)) return;
  empty.hidden = true;
  canvas.hidden = false;
  if (packet.flags & FLAG_FALLBACK) {
    setNotice("Face detection is unavailable, so the whole frame is blurred.", "warn");
  } else {
    setNotice(versionNotice, versionNotice ? "warn" : "");
  }
  shown += 1;
  latencyJpeg = (packet.flags & FLAG_JPEG) !== 0;
  accumulateLatency(packet.timingsMs);
  const now = performance.now();
  if (now - windowStart >= 1000) {
    viewerFps = shown * 1000 / (now - windowStart);
    fields.fps.textContent = viewerFps.toFixed(1);
    shown = 0;
    windowStart = now;
    renderLatency();
  }
  fields.inference.textContent = `${packet.timingsMs.inference.toFixed(1)} ms`;
  fields.regions.textContent = String(packet.regions);
}

async function disconnect() {
  const current = session;
  session = null;
  versionNotice = null;
  if (current) await current.close();
  setConnected(false);
}

// ---------------------------------------------------------------------------------------------------------------
// Step 1: flash the offered firmware through the EVB's J-Link (helia-flash over WebUSB).

const flashButton = document.querySelector("#flash");
const flashStatus = document.querySelector("#flash-status");
const flashProgress = document.querySelector("#flash-progress");
const firmwareFields = {
  version: document.querySelector("#fw-version"),
  size: document.querySelector("#fw-size"),
  sha: document.querySelector("#fw-sha"),
};
let firmware = null;
let flashing = false;

function setFlashStatus(text, tone = "") {
  flashStatus.textContent = text ?? "";
  flashStatus.dataset.tone = tone;
}

// A dismissed device chooser: WebUSB's NotFoundError, which helia-flash wraps in its own error.
function chooserDismissed(error) {
  return error?.name === "NotFoundError" || /No device selected/i.test(error?.message ?? "");
}

async function loadFirmwareInfo() {
  try {
    const response = await fetch("./firmware/build-info.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`no firmware on this server (HTTP ${response.status})`);
    firmware = parseBuildInfo(await response.json());
    firmwareFields.version.textContent = firmware.version;
    firmwareFields.size.textContent = `${(firmware.bytes / 1024).toFixed(0)} KB`;
    firmwareFields.sha.textContent = firmware.sha256;
    flashButton.disabled = !("usb" in navigator);
  } catch (error) {
    firmware = null;
    flashButton.disabled = true;
    setFlashStatus(`Firmware unavailable: ${error.message}.`, "error");
  }
}

async function flashFirmware() {
  if (flashing || !firmware) return;
  flashing = true;
  flashButton.disabled = true;
  flashProgress.hidden = false;
  flashProgress.value = 0;
  try {
    setFlashStatus("Downloading the firmware…");
    const response = await fetch(`./firmware/${firmware.image}`, { cache: "no-store" });
    if (!response.ok) throw new Error(`firmware download failed (HTTP ${response.status})`);
    const data = await response.arrayBuffer();
    await verifyImage(firmware, data, (alg, bytes) => crypto.subtle.digest(alg, bytes));
    setFlashStatus("Loading the flasher…");
    const { HeliaFlashSession, prepareFlash } = await import("./vendor/helia-flash/index.js?v=dev");
    const prepared = await prepareFlash({
      device: firmware.device,
      images: [{ name: firmware.image, format: "bin", data, address: firmware.address }],
      runAfter: true,
    });
    // The board restarts after flashing, which ends any video session.
    if (session) await disconnect();
    const flasher = new HeliaFlashSession({
      onEvent(event) {
        if (event.type !== "progress") return;
        if (Number.isFinite(event.percent)) flashProgress.value = Math.max(0, Math.min(100, event.percent));
        setFlashStatus(`${event.stage} ${Math.round(event.percent ?? 0)}%`);
      },
    });
    try {
      const result = await flasher.connectAndFlash(prepared);
      flashProgress.value = 100;
      setFlashStatus(`Flashed and verified ${result.bytesProgrammed} bytes. The board restarts; continue with step 2.`,
        "ok");
    } finally {
      await flasher.disconnect?.().catch(() => undefined);
    }
  } catch (error) {
    if (chooserDismissed(error)) setFlashStatus("No J-Link was chosen.");
    else setFlashStatus(`Flashing failed: ${error.message}`, "error");
  } finally {
    flashing = false;
    flashButton.disabled = !firmware;
  }
}

// Warns, for the whole session, when the board runs other firmware than this page offers.
function checkBoardVersion(device) {
  versionNotice = null;
  if (!firmware) return;
  const running = boardVersion(device.serialNumber);
  if (running === null) {
    versionNotice = "This board runs other firmware. Flash it in step 1 to use this page's version.";
  } else if (running !== firmware.version) {
    versionNotice = `The board runs firmware ${running}; this page offers ${firmware.version}. Flash it in step 1.`;
  }
  if (versionNotice) setNotice(versionNotice, "warn");
}

async function connect() {
  button.disabled = true;
  setNotice(null);
  try {
    const device = await navigator.usb.requestDevice({
      filters: [{ vendorId: USB_VENDOR_ID, productId: USB_PRODUCT_ID }],
    });
    const next = new FaceBlurSession(device, {
      onPacket: draw,
      onClosed: (error) => {
        if (session !== next) return;
        session = null;
        setConnected(false);
        if (error) setNotice("Connection to the board was lost.", "error");
      },
    });
    await next.open();
    session = next;
    checkBoardVersion(device);
    windowStart = performance.now();
    shown = 0;
    setConnected(true);
  } catch (error) {
    setConnected(false);
    if (!chooserDismissed(error)) setNotice(error.message, "error");
  }
}

if (!("usb" in navigator)) {
  button.disabled = true;
  flashButton.disabled = true;
  setNotice("This browser does not support WebUSB. Open this page in Chrome or Edge on a desktop computer.", "error");
  setFlashStatus("This browser does not support WebUSB. Open this page in Chrome or Edge on a desktop computer.",
    "error");
} else {
  button.addEventListener("click", () => (session ? disconnect() : connect()));
  flashButton.addEventListener("click", () => void flashFirmware());
  navigator.usb.addEventListener("disconnect", (event) => {
    if (session?.device === event.device) {
      disconnect();
      setNotice("The board was disconnected.", "error");
    }
  });
  window.addEventListener("pagehide", () => {
    session?.close();
  });
}
loadFirmwareInfo();
