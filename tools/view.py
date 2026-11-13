#!/usr/bin/env python3
"""Live viewer for the nsx-face-blur app (USB vendor interface, CAFE:4013)."""
import argparse
import struct
import sys
import time
import zlib

MAGIC = 0x33564246  # "FBV3"
TIMING_FIELDS = ("capture_wait", "camera_transfer", "decode", "preprocess", "inference", "postprocess", "blur",
                 "pipeline", "downsample", "crc", "usb_send", "frame_period", "encode", "frame_age")
HEADER = struct.Struct("<IHHIIIHBB" + "I" * len(TIMING_FIELDS))
assert HEADER.size == 80
FLAG_FALLBACK = 0x01
FLAG_JPEG = 0x02
MAX_JPEG = 64 * 1024
FLAG_CAMERA_DOWN = 0x40
FLAG_MODEL_FAILED = 0x80
MAX_PAYLOAD = 320 * 240 * 2
VID, PID = 0xCAFE, 0x4013
USB_SET_CONTROL_LINE_STATE = 0x22


class FrameParser:
    """Reassembles frames from a byte stream, resynchronizing on the magic and rejecting bad CRCs."""

    def __init__(self):
        self.buf = bytearray()
        self.crc_errors = 0
        self.resyncs = 0

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            start = self.buf.find(struct.pack("<I", MAGIC))
            if start < 0:
                keep = min(3, len(self.buf))
                if len(self.buf) > keep:
                    self.resyncs += 1
                del self.buf[: len(self.buf) - keep]
                return out
            if start > 0:
                self.resyncs += 1
                del self.buf[:start]
            if len(self.buf) < HEADER.size:
                return out
            fields = HEADER.unpack_from(self.buf)
            _, w, h, seq, size, crc, fps, regions, flags = fields[:9]
            timings_ms = {k: v / 1000.0 for k, v in zip(TIMING_FIELDS, fields[9:])}
            jpeg = bool(flags & FLAG_JPEG)
            bad = (not 4 <= size <= MAX_JPEG or not w or not h) if jpeg else (size > MAX_PAYLOAD or (size and size != w * h * 2))
            if bad:
                self.resyncs += 1
                del self.buf[:4]
                continue
            if len(self.buf) < HEADER.size + size:
                return out
            payload = bytes(self.buf[HEADER.size : HEADER.size + size])
            del self.buf[: HEADER.size + size]
            if size and zlib.crc32(payload) != crc:
                self.crc_errors += 1
                continue
            if jpeg and not (payload[:2] == b"\xff\xd8" and payload[-2:] == b"\xff\xd9"):
                self.crc_errors += 1
                continue
            out.append(dict(width=w, height=h, sequence=seq, payload=payload, fps=fps / 100.0, regions=regions,
                            flags=flags, jpeg=jpeg, timings_ms=timings_ms))


def rgb565_to_bgr(payload, width, height):
    import numpy as np

    v = np.frombuffer(payload, dtype="<u2").reshape(height, width)
    r = ((v >> 11) & 0x1F) * 255 // 31
    g = ((v >> 5) & 0x3F) * 255 // 63
    b = (v & 0x1F) * 255 // 31
    return np.dstack((b, g, r)).astype("uint8")


def frame_to_bgr(frame):
    if frame["jpeg"]:
        import cv2
        import numpy as np

        image = cv2.imdecode(np.frombuffer(frame["payload"], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("undecodable JPEG frame")
        return image
    return rgb565_to_bgr(frame["payload"], frame["width"], frame["height"])


def status_text(frame):
    if frame["flags"] & FLAG_MODEL_FAILED:
        return "Model failed its check: no frames (fail-closed)"
    if frame["flags"] & FLAG_CAMERA_DOWN:
        return "Camera unavailable: retrying"
    return None


def open_device():
    import libusb_package
    import usb.core
    import usb.util

    dev = libusb_package.find(idVendor=VID, idProduct=PID)
    if dev is None:
        sys.exit("NSX Face Blur (CAFE:4013) not found on USB. Is the target USB port connected?")
    cfg = dev.get_active_configuration()
    intf = usb.util.find_descriptor(cfg, bInterfaceClass=0xFF)
    if intf is None:
        sys.exit("Device has no vendor interface")
    usb.util.claim_interface(dev, intf.bInterfaceNumber)
    ep_in = usb.util.find_descriptor(
        intf, custom_match=lambda e: usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN)
    if ep_in is None:
        sys.exit("Vendor interface has no IN endpoint")
    dev.ctrl_transfer(0x21, USB_SET_CONTROL_LINE_STATE, 1, intf.bInterfaceNumber)
    return dev, intf, ep_in


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until q)")
    ap.add_argument("--no-window", action="store_true", help="print statistics only")
    ap.add_argument("--save", help="write the first received frame to this PNG")
    ap.add_argument("--scale", type=int, default=3, help="display scale")
    args = ap.parse_args()

    import usb.core

    dev, intf, ep_in = open_device()
    parser = FrameParser()
    start = time.monotonic()
    received = 0
    last = None
    saved = False
    size = 65536
    cv2 = None
    if not args.no_window or args.save:
        import cv2
    try:
        while True:
            if args.seconds and time.monotonic() - start >= args.seconds:
                break
            try:
                data = ep_in.read(size, timeout=1000)
            except usb.core.USBTimeoutError:
                continue
            for frame in parser.feed(bytes(data)):
                text = status_text(frame)
                if text:
                    print(text)
                    continue
                received += 1
                last = frame
                image = frame_to_bgr(frame) if cv2 else None
                if args.save and not saved:
                    cv2.imwrite(args.save, image)
                    saved = True
                if not args.no_window:
                    shown = cv2.resize(image, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
                    label = f"device {frame['fps']:.1f} fps  inf {frame['timings_ms']['inference']:.1f} ms  regions {frame['regions']}"
                    if frame["flags"] & FLAG_FALLBACK:
                        label += "  FALLBACK"
                    cv2.putText(shown, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.imshow("NSX Face Blur (sanitized frames only)", shown)
            if not args.no_window and (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        try:
            dev.ctrl_transfer(0x21, USB_SET_CONTROL_LINE_STATE, 0, intf.bInterfaceNumber)
        except usb.core.USBError:
            pass
        import usb.util

        usb.util.release_interface(dev, intf.bInterfaceNumber)
        if cv2 and not args.no_window:
            cv2.destroyAllWindows()
    elapsed = time.monotonic() - start
    print(f"received {received} frames in {elapsed:.1f} s = {received / elapsed:.1f} fps on the viewer, "
          f"crc_errors {parser.crc_errors}, resyncs {parser.resyncs}")
    if last:
        t = last["timings_ms"]
        print(f"last frame {last['width']}x{last['height']}: device {last['fps']:.2f} fps, regions {last['regions']}")
        print("  " + ", ".join(f"{k} {v:.1f} ms" for k, v in t.items()))
    return 0 if received else 1


if __name__ == "__main__":
    sys.exit(main())
