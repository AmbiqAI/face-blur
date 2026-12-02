import { AccordionContent, AccordionItem, AccordionTrigger, Accordion } from '@ambiqai/helia-ui/react/accordion';
import { Button } from '@ambiqai/helia-ui/react/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@ambiqai/helia-ui/react/dialog';
import { Progress } from '@ambiqai/helia-ui/react/progress';

import type { UseFlashResult } from '../device/flash';

interface SetupDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  flash: UseFlashResult;
  onFlash: () => void;
  onConnect: () => void;
  connectDisabled: boolean;
}

const WIRING: readonly [string, string][] = [
  ['SCK', 'GPIO 5'],
  ['MOSI', 'GPIO 6'],
  ['MISO', 'GPIO 7'],
  ['CS', 'GPIO 17'],
  ['VCC / GND', '+3V3 / GND'],
];

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <section className="flex flex-col gap-2" aria-label={`Step ${String(n)}: ${title}`}>
      <h3 className="text-card-title font-semibold text-ink">
        {n} · {title}
      </h3>
      {children}
    </section>
  );
}

export function SetupDialog({ open, onOpenChange, flash, onFlash, onConnect, connectDisabled }: SetupDialogProps) {
  const firmware = flash.firmware;
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[90dvh] overflow-y-auto sm:max-w-2xl" data-testid="setup-dialog">
        <DialogHeader>
          <DialogTitle>Set up your board</DialogTitle>
          <DialogDescription>
            An Apollo330P EVB, an Arducam Mega camera (OV5640, SPI), two USB cables and Chrome or Edge on a desktop
            computer.
          </DialogDescription>
        </DialogHeader>

        <Step n={1} title="Wire">
          <table className="text-label">
            <thead>
              <tr className="text-left text-ink-muted">
                <th className="pr-6 font-semibold">Camera</th>
                <th className="font-semibold">EVB</th>
              </tr>
            </thead>
            <tbody>
              {WIRING.map(([camera, evb]) => (
                <tr key={camera} className="border-t border-hairline">
                  <td className="py-1 pr-6">{camera}</td>
                  <td className="py-1">{evb}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-label text-ink-secondary">
            Put the J10 jumpers on pins 1-2 and 7-8; the board's own USB port (the video stream) needs them. Connect
            both USB ports to the computer: the J-Link port (for flashing) and the Apollo USB port (for the video).
          </p>
        </Step>

        <Step n={2} title="Flash">
          <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-label" data-testid="firmware-info">
            <dt className="text-ink-muted">Firmware</dt>
            <dd className="tabular-nums" data-testid="fw-version">
              {firmware?.version ?? '–'}
            </dd>
            <dt className="text-ink-muted">Size</dt>
            <dd className="tabular-nums">{firmware ? `${(firmware.bytes / 1024).toFixed(0)} KB` : '–'}</dd>
            <dt className="text-ink-muted">SHA-256</dt>
            <dd className="font-mono text-caption [overflow-wrap:anywhere]">{firmware?.sha256 ?? '–'}</dd>
          </dl>
          <div className="flex flex-wrap items-center gap-3">
            <Button
              onClick={onFlash}
              disabled={!firmware || flash.flashing || flash.unsupported !== null}
              data-testid="flash-button"
            >
              {flash.flashing ? 'Flashing…' : 'Flash firmware'}
            </Button>
            <span className="text-label text-ink-secondary">
              Choose the J-Link in the dialog. The board restarts when it is done. Skip this when the board already
              runs this firmware.
            </span>
          </div>
          {flash.flashing || flash.progress > 0 ? <Progress value={flash.progress} aria-label="Flash progress" /> : null}
          <p
            role="status"
            data-testid="flash-status"
            data-tone={flash.tone}
            className={`text-label ${flash.tone === 'error' ? 'text-destructive' : 'text-ink-secondary'}`}
          >
            {flash.unsupported ?? flash.status}
          </p>
        </Step>

        <Step n={3} title="Connect">
          <div>
            <Button
              variant="outline"
              disabled={connectDisabled}
              onClick={() => {
                onOpenChange(false);
                onConnect();
              }}
            >
              Connect and view
            </Button>
          </div>
        </Step>

        <Accordion type="single" collapsible>
          <AccordionItem value="troubleshooting">
            <AccordionTrigger>Troubleshooting</AccordionTrigger>
            <AccordionContent>
              <ul className="list-disc pl-5">
                <li>Only one program can use the J-Link or the video stream at a time: close J-Link tools and other tabs of this page first.</li>
                <li>
                  On Windows, the browser can flash only after the J-Link's driver is switched to WinUSB with Zadig;
                  SEGGER's tools stop working until you switch it back.
                </li>
                <li>
                  "Camera unavailable": reseat the camera jumpers, or replace them. Worn jumper wires corrupt the SPI
                  clock and the camera cannot be read.
                </li>
              </ul>
            </AccordionContent>
          </AccordionItem>
        </Accordion>
      </DialogContent>
    </Dialog>
  );
}
