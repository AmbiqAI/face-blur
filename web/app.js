import {
  FLAG_FALLBACK,
  FaceBlurSession,
  USB_PRODUCT_ID,
  USB_VENDOR_ID,
  rgb565ToRgba,
  statusMessage,
} from "./face_blur_device.js";

const button = document.querySelector("#connect");
const canvas = document.querySelector("#frame");
const empty = document.querySelector("#empty");
const notice = document.querySelector("#notice");
const fields = {
  fps: document.querySelector("#fps"),
  inference: document.querySelector("#inference"),
  regions: document.querySelector("#regions"),
};
const context = canvas.getContext("2d", { alpha: false });

let session = null;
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
  }
}

function draw(packet) {
  const status = statusMessage(packet.flags);
  if (status) {
    setNotice(status, "error");
    return;
  }
  if (!image || image.width !== packet.width || image.height !== packet.height) {
    canvas.width = packet.width;
    canvas.height = packet.height;
    image = context.createImageData(packet.width, packet.height);
  }
  rgb565ToRgba(packet.payload, image.data);
  context.putImageData(image, 0, 0);
  empty.hidden = true;
  canvas.hidden = false;
  if (packet.flags & FLAG_FALLBACK) {
    setNotice("Face detection is unavailable, so the whole frame is blurred.", "warn");
  } else {
    setNotice(null);
  }
  shown += 1;
  const now = performance.now();
  if (now - windowStart >= 1000) {
    fields.fps.textContent = (shown * 1000 / (now - windowStart)).toFixed(1);
    shown = 0;
    windowStart = now;
  }
  fields.inference.textContent = `${packet.inferenceMs.toFixed(1)} ms`;
  fields.regions.textContent = String(packet.regions);
}

async function disconnect() {
  const current = session;
  session = null;
  if (current) await current.close();
  setConnected(false);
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
    windowStart = performance.now();
    shown = 0;
    setConnected(true);
  } catch (error) {
    setConnected(false);
    if (error.name !== "NotFoundError") setNotice(error.message, "error");
  }
}

if (!("usb" in navigator)) {
  button.disabled = true;
  setNotice("This browser does not support WebUSB. Open this page in Chrome or Edge.", "error");
} else {
  button.addEventListener("click", () => (session ? disconnect() : connect()));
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
