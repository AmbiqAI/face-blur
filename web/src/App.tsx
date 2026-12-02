import { useCallback, useEffect, useMemo, useState } from 'react';

import { Accordion } from '@ambiqai/helia-ui/react/accordion';
import { Alert, AlertDescription } from '@ambiqai/helia-ui/react/alert';
import { Button } from '@ambiqai/helia-ui/react/button';
import { Toaster } from '@ambiqai/helia-ui/react/sonner';

import { AboutDemo } from './components/AboutDemo';
import { BrandFooter } from './components/BrandFooter';
import { HeroLine } from './components/HeroLine';
import { LatencyBreakdown } from './components/LatencyBreakdown';
import { PlatformBand } from './components/PlatformBand';
import { SetupDialog } from './components/SetupDialog';
import { StatsTiles } from './components/StatsTiles';
import { TopBar } from './components/TopBar';
import { VideoPanel } from './components/VideoPanel';
import type { ConnectionState } from './connection';
import { FaceBlurBoardSource } from './device/face-blur-source';
import { boardVersion } from './device/firmware';
import { useFlash } from './device/flash';
import { SimulatedFrameSource } from './device/simulated-source';
import { chooserDismissed, type FrameSource } from './device/source';
import { useFaceStream } from './device/use-stream';
import { useTheme } from './theme';

const SETUP_SEEN_KEY = 'face-blur-setup-seen';

function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function setupSeen(): boolean {
  try {
    return localStorage.getItem(SETUP_SEEN_KEY) === '1';
  } catch {
    return true; // storage blocked: do not pop the dialog on every visit
  }
}

function markSetupSeen(): void {
  try {
    localStorage.setItem(SETUP_SEEN_KEY, '1');
  } catch {
    /* private mode: the dialog may show again next visit */
  }
}

// ?source=simulated swaps the board for a synthetic stream (development, tests, previews).
function createSource(): FrameSource {
  const simulated = new URLSearchParams(window.location.search).get('source') === 'simulated';
  return simulated ? new SimulatedFrameSource() : new FaceBlurBoardSource();
}

interface Notice {
  text: string;
  tone: 'warn' | 'error';
}

export default function App() {
  const { choice, setChoice } = useTheme();
  // Built once and kept: the source owns the USB handle (or a timer), so a re-render must not rebuild it.
  const source = useMemo(() => createSource(), []);
  const simulated = source.id === 'simulated';
  const support = source.support();

  const { canvasRef, snapshot, reset } = useFaceStream(source);
  const flash = useFlash(support.supported ? null : (support.reason ?? 'WebUSB is unavailable.'));

  const [state, setState] = useState<ConnectionState>('disconnected');
  const [notice, setNotice] = useState<Notice | null>(null);
  const [boardSerial, setBoardSerial] = useState<string | undefined>(undefined);
  const [setupOpen, setSetupOpen] = useState(() => !simulated && !setupSeen());

  const connect = useCallback(() => {
    setState('connecting');
    setNotice(null);
    reset();
    source
      .connect()
      .then((info) => {
        setBoardSerial(info.boardSerial);
        setState('connected');
      })
      .catch((error: unknown) => {
        const dismissed = chooserDismissed(error);
        setState(dismissed ? 'disconnected' : 'error');
        if (!dismissed) setNotice({ text: messageOf(error), tone: 'error' });
      });
  }, [source, reset]);

  const disconnect = useCallback(async () => {
    await source.disconnect().catch(() => undefined);
    setState('disconnected');
    setBoardSerial(undefined);
    reset();
  }, [source, reset]);

  const changeSetupOpen = useCallback((open: boolean) => {
    setSetupOpen(open);
    if (!open) markSetupSeen();
  }, []);

  useEffect(
    () =>
      source.onClosed((error) => {
        setState('disconnected');
        setBoardSerial(undefined);
        reset();
        if (error) setNotice({ text: 'Connection to the board was lost.', tone: 'error' });
      }),
    [source, reset],
  );

  useEffect(() => {
    if (!(source instanceof FaceBlurBoardSource) || !('usb' in navigator)) return;
    const onDisconnect = (event: USBConnectionEvent): void => {
      if (!source.isStreaming(event.device)) return;
      void disconnect().then(() => {
        setNotice({ text: 'The board was disconnected.', tone: 'error' });
      });
    };
    navigator.usb.addEventListener('disconnect', onDisconnect);
    return () => {
      navigator.usb.removeEventListener('disconnect', onDisconnect);
    };
  }, [source, disconnect]);

  useEffect(() => {
    const onHide = (): void => {
      void source.disconnect();
    };
    window.addEventListener('pagehide', onHide);
    return () => {
      window.removeEventListener('pagehide', onHide);
      void source.disconnect();
    };
  }, [source]);

  const offered = flash.firmware?.version ?? null;
  const running = boardVersion(boardSerial);
  const versionNotice =
    state === 'connected' && !simulated && offered !== null && running !== offered
      ? running === null
        ? "This board runs other firmware. Flash this page's version from Set up board."
        : `The board runs firmware ${running}; this page offers ${offered}. Flash it from Set up board.`
      : null;

  const alerts: Notice[] = [];
  if (notice) alerts.push(notice);
  if (snapshot.deviceStatus) alerts.push({ text: snapshot.deviceStatus, tone: 'error' });
  if (snapshot.fallback) {
    alerts.push({ text: 'Face detection is unavailable, so the whole frame is blurred.', tone: 'warn' });
  }
  if (simulated) {
    alerts.push({
      text: 'Simulated stream: the picture and numbers are synthetic, not measurements from a board.',
      tone: 'warn',
    });
  }
  if (versionNotice) alerts.push({ text: versionNotice, tone: 'warn' });

  const connectDisabled = !support.supported;
  const flashNow = useCallback(() => {
    void flash.flash(disconnect);
  }, [flash, disconnect]);

  return (
    <div className="flex min-h-dvh flex-col bg-surface-canvas text-ink">
      <TopBar
        state={state}
        simulated={simulated}
        themeChoice={choice}
        onThemeChange={setChoice}
        onSetup={() => {
          changeSetupOpen(true);
        }}
        onConnect={connect}
        onDisconnect={() => void disconnect()}
        connectDisabled={connectDisabled}
      />
      <HeroLine />

      <main className="mx-auto grid w-full max-w-7xl flex-1 gap-4 p-4 lg:grid-cols-[minmax(0,1fr)_22rem]">
        <div className="flex min-w-0 flex-col gap-3">
          <VideoPanel
            canvasRef={canvasRef}
            hasFrame={snapshot.hasFrame}
            connected={state === 'connected'}
            connecting={state === 'connecting'}
            connectDisabled={connectDisabled}
            onConnect={connect}
            onSetup={() => {
              changeSetupOpen(true);
            }}
          />
          {!support.supported ? (
            <Alert variant="destructive" data-testid="unsupported">
              <AlertDescription>{support.reason}</AlertDescription>
            </Alert>
          ) : null}
          {alerts.map((alert) => (
            <Alert
              key={alert.text}
              variant={alert.tone === 'error' ? 'destructive' : 'default'}
              data-testid="notice"
              data-tone={alert.tone}
            >
              <AlertDescription className="flex flex-wrap items-center gap-3">
                <span>{alert.text}</span>
                {alert.text === versionNotice ? (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => {
                      changeSetupOpen(true);
                    }}
                  >
                    Open setup
                  </Button>
                ) : null}
              </AlertDescription>
            </Alert>
          ))}
        </div>

        <aside className="flex min-w-0 flex-col gap-4">
          <StatsTiles snapshot={snapshot} />
          <Accordion type="multiple" className="rounded-lg border border-hairline bg-surface-card">
            <LatencyBreakdown view={snapshot.latency} />
            <AboutDemo offeredVersion={offered} boardVersion={running} />
          </Accordion>
        </aside>
      </main>

      <PlatformBand />
      <BrandFooter />

      <SetupDialog
        open={setupOpen}
        onOpenChange={changeSetupOpen}
        flash={flash}
        onFlash={flashNow}
        onConnect={connect}
        connectDisabled={connectDisabled}
      />
      <Toaster />
    </div>
  );
}
