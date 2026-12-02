import type { RefObject } from 'react';

import { Button } from '@ambiqai/helia-ui/react/button';

interface VideoPanelProps {
  canvasRef: RefObject<HTMLCanvasElement | null>;
  hasFrame: boolean;
  connected: boolean;
  connecting: boolean;
  connectDisabled: boolean;
  onConnect: () => void;
  onSetup: () => void;
}

export function VideoPanel({
  canvasRef,
  hasFrame,
  connected,
  connecting,
  connectDisabled,
  onConnect,
  onSetup,
}: VideoPanelProps) {
  return (
    <div
      className="relative aspect-[4/3] overflow-hidden rounded-lg border border-hairline bg-surface-card"
      data-testid="video-panel"
    >
      <canvas
        ref={canvasRef}
        width={320}
        height={240}
        hidden={!hasFrame}
        className="block h-full w-full"
        data-testid="video-canvas"
      />
      {hasFrame ? null : (
        <div
          className="absolute inset-0 grid place-items-center p-4 text-center"
          data-testid="video-empty"
        >
          <div className="flex max-w-sm flex-col items-center gap-3">
            <p className="text-card-title font-semibold text-ink">
              {connected ? 'Waiting for the first frame…' : 'Connect the board to start the video'}
            </p>
            <p className="text-label text-ink-secondary">
              Faces are blurred on the board before the picture reaches this page. Runs on the heliaAI platform.
            </p>
            {connected ? null : (
              <div className="flex flex-wrap justify-center gap-2">
                <Button onClick={onConnect} disabled={connecting || connectDisabled}>
                  {connecting ? 'Connecting…' : 'Connect board'}
                </Button>
                <Button variant="outline" onClick={onSetup}>
                  First time? Set up your board
                </Button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
