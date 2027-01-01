import { useEffect, useState } from 'react';
import type { ClientConfigSummary } from './api/clientConfig.ts';
import type {
  ExtensionStateSnapshot,
  ModelCandidateSummary,
  ModelStatusSummary,
  PreviousModelSummary,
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
  const [modelStatus, setModelStatus] = useState<ModelStatusSummary | null>(
    null,
  );
  const [previousModel, setPreviousModel] =
    useState<PreviousModelSummary | null>(null);
  const [modelCandidate, setModelCandidate] =
    useState<ModelCandidateSummary | null>(null);
  const [candidateError, setCandidateError] = useState<string | null>(null);
  const [candidateBusy, setCandidateBusy] = useState(false);
  const [clientConfig, setClientConfig] = useState<ClientConfigSummary>({
    configured: false,
    clientId: null,
  });
  const [clientConfigError, setClientConfigError] = useState<string | null>(
    null,
  );
  const [clientConfigBusy, setClientConfigBusy] = useState(false);

  const applySnapshot = (snapshot: ExtensionStateSnapshot | null) => {
    if (!snapshot) {
      return;
    }
    setScanHistory(toScanRecords(snapshot.history));
    setLatestResult(snapshot.latestResult);
    setLatestError(snapshot.latestError);
    setModelStatus(snapshot.modelStatus);
    setPreviousModel(snapshot.previousModel);
    setModelCandidate(snapshot.modelCandidate);
    setCandidateError(snapshot.candidateError);
    setClientConfig(snapshot.clientConfig);
    setClientConfigError(snapshot.clientConfigError);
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

  const handleSaveCandidate = async (bundle: unknown) => {
    setCandidateBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_SAVE_CANDIDATE',
        bundle,
      });
      if (!snapshot) {
        setCandidateError(
          'Unable to reach the extension background worker to save the candidate.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setCandidateBusy(false);
    }
  };

  const handleDiscardCandidate = async () => {
    setCandidateBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_DISCARD_CANDIDATE',
      });
      if (!snapshot) {
        setCandidateError(
          'Unable to reach the extension background worker to discard the candidate.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setCandidateBusy(false);
    }
  };

  const handleApproveCandidate = async () => {
    setCandidateBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_APPROVE_CANDIDATE',
      });
      if (!snapshot) {
        setCandidateError(
          'Unable to reach the extension background worker to approve the candidate.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setCandidateBusy(false);
    }
  };

  const handleActivateCandidate = async () => {
    setCandidateBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_ACTIVATE_CANDIDATE',
      });
      if (!snapshot) {
        setCandidateError(
          'Unable to reach the extension background worker to activate the approved model.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setCandidateBusy(false);
    }
  };

  const handleRollbackModel = async () => {
    setCandidateBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_ROLLBACK_MODEL',
      });
      if (!snapshot) {
        setCandidateError(
          'Unable to reach the extension background worker to roll back the model.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setCandidateBusy(false);
    }
  };

  const handleSaveClientCredentials = async (
    clientId: string,
    clientToken: string,
  ): Promise<boolean> => {
    setClientConfigBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_SAVE_CLIENT_CREDENTIALS',
        clientId,
        clientToken,
      });
      if (!snapshot) {
        setClientConfigError(
          'Unable to reach the extension background worker to save credentials.',
        );
        return false;
      }
      applySnapshot(snapshot);
      return !snapshot.clientConfigError;
    } finally {
      setClientConfigBusy(false);
    }
  };

  const handleClearClientCredentials = async () => {
    setClientConfigBusy(true);
    try {
      const snapshot = await sendBackgroundMessage({
        type: 'HOAXPROTEKT_CLEAR_CLIENT_CREDENTIALS',
      });
      if (!snapshot) {
        setClientConfigError(
          'Unable to reach the extension background worker to clear credentials.',
        );
        return;
      }
      applySnapshot(snapshot);
    } finally {
      setClientConfigBusy(false);
    }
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
          <Settings
            onClose={() => setActiveRoute(previousRoute)}
            modelStatus={modelStatus}
            previousModel={previousModel}
            modelCandidate={modelCandidate}
            candidateError={candidateError}
            candidateBusy={candidateBusy}
            onSaveCandidate={handleSaveCandidate}
            onApproveCandidate={handleApproveCandidate}
            onActivateCandidate={handleActivateCandidate}
            onDiscardCandidate={handleDiscardCandidate}
            onRollbackModel={handleRollbackModel}
            clientConfig={clientConfig}
            clientConfigError={clientConfigError}
            clientConfigBusy={clientConfigBusy}
            onSaveClientCredentials={handleSaveClientCredentials}
            onClearClientCredentials={handleClearClientCredentials}
          />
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
