import { Badge } from '@ambiqai/helia-ui/react/badge';
import { Button } from '@ambiqai/helia-ui/react/button';

import { HUB_URL } from '../brand';
import type { ConnectionState } from '../connection';
import type { ThemeChoice } from '../theme';
import { ThemeToggle } from './ThemeToggle';

const TONE: Record<ConnectionState, 'default' | 'secondary' | 'outline' | 'destructive'> = {
  disconnected: 'outline',
  connecting: 'secondary',
  connected: 'default',
  error: 'destructive',
};
const LABEL: Record<ConnectionState, string> = {
  disconnected: 'Disconnected',
  connecting: 'Connecting',
  connected: 'Streaming',
  error: 'Error',
};

interface TopBarProps {
  state: ConnectionState;
  simulated: boolean;
  themeChoice: ThemeChoice;
  onThemeChange: (next: ThemeChoice) => void;
  onSetup: () => void;
  onConnect: () => void;
  onDisconnect: () => void;
  connectDisabled: boolean;
}

export function TopBar({
  state,
  simulated,
  themeChoice,
  onThemeChange,
  onSetup,
  onConnect,
  onDisconnect,
  connectDisabled,
}: TopBarProps) {
  const connected = state === 'connected';
  return (
    <header className="flex flex-wrap items-center gap-x-3 gap-y-2 border-b border-hairline bg-surface-paper px-4 py-3">
      <a
        href={HUB_URL}
        target="_blank"
        rel="noopener noreferrer"
        data-testid="platform-tag"
        className="rounded-pill border border-hairline px-3 py-1 text-meta font-semibold text-ink-secondary hover:bg-subtle hover:text-ink"
      >
        heliaAI platform
      </a>
      <h1 className="text-card-title font-semibold text-ink">Face Blur</h1>
      <Badge variant={TONE[state]} data-testid="connection-badge" data-state={state}>
        {LABEL[state]}
      </Badge>
      {simulated ? (
        <Badge variant="secondary" data-testid="simulated-badge">
          Simulated stream
        </Badge>
      ) : null}
      <div className="ml-auto flex flex-wrap items-center gap-2">
        <Button variant="outline" onClick={onSetup} data-testid="setup-button">
          Set up board
        </Button>
        <Button
          variant={connected ? 'outline' : 'default'}
          disabled={state === 'connecting' || connectDisabled}
          onClick={connected ? onDisconnect : onConnect}
          data-testid="connect-button"
        >
          {connected ? 'Disconnect' : state === 'connecting' ? 'Connecting…' : 'Connect'}
        </Button>
        <ThemeToggle choice={themeChoice} onChange={onThemeChange} />
      </div>
    </header>
  );
}
