import {
  FaceBlurSession,
  USB_PRODUCT_ID,
  USB_VENDOR_ID,
} from './protocol.ts';
import {
  Emitter,
  webUsbSupport,
  type ClosedListener,
  type ConnectInfo,
  type FrameListener,
  type FrameSource,
  type SourceSupport,
} from './source.ts';

// The board's video stream over WebUSB (ported from the earlier face_blur_device.js session).
export class FaceBlurBoardSource implements FrameSource {
  readonly id = 'board' as const;
  readonly label = 'Apollo330P board';

  private readonly frames = new Emitter<Parameters<FrameListener>[0]>();
  private readonly closed = new Emitter<unknown>();
  private session: FaceBlurSession | undefined;

  support(): SourceSupport {
    return webUsbSupport();
  }

  async connect(): Promise<ConnectInfo> {
    const support = this.support();
    if (!support.supported) throw new Error(support.reason);
    // Must run inside the click that called it: the chooser needs a live user activation, which an await consumes.
    const device = await navigator.usb.requestDevice({
      filters: [{ vendorId: USB_VENDOR_ID, productId: USB_PRODUCT_ID }],
    });
    const next: FaceBlurSession = new FaceBlurSession(device, {
      onPacket: (packet) => {
        this.frames.emit(packet);
      },
      onClosed: (error) => {
        if (this.session !== next) return;
        this.session = undefined;
        this.closed.emit(error);
      },
    });
    await next.open();
    this.session = next;
    return { boardSerial: device.serialNumber ?? undefined };
  }

  async disconnect(): Promise<void> {
    const current = this.session;
    this.session = undefined;
    if (current) await current.close();
  }

  /** Whether `device` is the one this source is streaming from. */
  isStreaming(device: USBDevice): boolean {
    return this.session?.device === device;
  }

  onFrame(listener: FrameListener): () => void {
    return this.frames.add(listener);
  }

  onClosed(listener: ClosedListener): () => void {
    return this.closed.add(listener);
  }
}
