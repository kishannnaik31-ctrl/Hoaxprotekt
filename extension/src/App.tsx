import { useEffect, useState } from 'react';
import type {
  ExtensionStateSnapshot,
  RuntimeMessage,
  SerializedExtensionError,
  StoredScanOutcome,
} from './ai/scanService.ts';
import { BottomNavigation } from './components/BottomNavigation';
import { Header } from './components/Header';
import { Dashboard } from './pages/Dashboard';
import { History } from './pages/History';
import { Settings } from './pages/Settings';
import type { PageRoute, ScanRecord } from './types';

function toScanRecords(outcomes: StoredScanOutcome[]): ScanRecord[] {
  return outcomes.map((item) => ({
    id: item.id,
    excerpt: item.summary,
    sourceDomain: item.sourceDomain,
    verdict: item.verdict,
    probability: item.probability,
    threshold: item.threshold,
    label: item.label,
    modelRound: item.modelRound,
    timestamp: item.timestamp,
  }));
}

function sendBackgroundMessage(
  message: RuntimeMessage,
): Promise<ExtensionStateSnapshot | null> {
  if (
    typeof chrome === 'undefined' ||
    !chrome.runtime ||
    typeof chrome.runtime.sendMessage !== 'function'
  ) {
    return Promise.resolve(null);
  }
  return chrome.runtime
    .sendMessage<ExtensionStateSnapshot>(message)
    .catch(() => null);
}

function App() {
  const [activeRoute, setActiveRoute] = useState<PageRoute>('dashboard');
  const [previousRoute, setPreviousRoute] =
    useState<Exclude<PageRoute, 'settings'>>('dashboard');
  const [scanHistory, setScanHistory] = useState<ScanRecord[]>([]);
  const [latestResult, setLatestResult] = useState<StoredScanOutcome | null>(
    null,
  );
  const [latestError, setLatestError] =
    useState<SerializedExtensionError | null>(null);

  const applySnapshot = (snapshot: ExtensionStateSnapshot | null) => {
    if (!snapshot) {
      return;
    }
    setScanHistory(toScanRecords(snapshot.history));
    setLatestResult(snapshot.latestResult);
    setLatestError(snapshot.latestError);
  };

  useEffect(() => {
    // Reads cached local state only; never triggers a backend network request on popup open.
    void sendBackgroundMessage({ type: 'HOAXPROTEKT_GET_STATE' }).then(
      applySnapshot,
    );
  }, []);

  const navigateTo = (route: PageRoute) => {
    if (route === activeRoute) {
      return;
    }

    if (activeRoute !== 'settings') {
      setPreviousRoute(activeRoute);
    }

    setActiveRoute(route);
  };

  const handleToggleSettings = () => {
    if (activeRoute === 'settings') {
      setActiveRoute(previousRoute);
      return;
    }

    setPreviousRoute(activeRoute);
    setActiveRoute('settings');
  };

  const handleCheckAvailability = () => {
    void sendBackgroundMessage({ type: 'HOAXPROTEKT_REFRESH_MODEL' }).then(
      applySnapshot,
    );
  };

  const handleDismissError = () => {
    void sendBackgroundMessage({ type: 'HOAXPROTEKT_CLEAR_ERROR' }).then(
      applySnapshot,
    );
  };

  const handleDismissResult = () => {
    void sendBackgroundMessage({ type: 'HOAXPROTEKT_CLEAR_RESULT' }).then(
      applySnapshot,
    );
  };

  return (
    <div className="app-shell">
      <Header
        isSettingsOpen={activeRoute === 'settings'}
        onNavigateHome={() => navigateTo('dashboard')}
        onToggleSettings={handleToggleSettings}
      />

      <main className="app-main">
        {activeRoute === 'dashboard' && (
          <Dashboard
            recentScans={scanHistory}
            onViewHistory={() => navigateTo('history')}
            latestResult={latestResult}
            onDismissResult={handleDismissResult}
            apiError={latestError}
            onCheckAvailability={handleCheckAvailability}
            onDismissError={handleDismissError}
          />
        )}
        {activeRoute === 'history' && (
          <History
            items={scanHistory}
            onBackToDashboard={() => navigateTo('dashboard')}
          />
        )}
        {activeRoute === 'settings' && (
          <Settings onClose={() => setActiveRoute(previousRoute)} />
        )}
      </main>

      <BottomNavigation
        activeRoute={activeRoute}
        onSelectRoute={navigateTo}
      />
    </div>
  );
}

export default App;
