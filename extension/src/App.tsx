import { useState } from 'react';
import { BottomNavigation } from './components/BottomNavigation';
import { Header } from './components/Header';
import { Dashboard } from './pages/Dashboard';
import { History } from './pages/History';
import { Settings } from './pages/Settings';
import type { PageRoute, ScanRecord } from './types';

// Phase 3 will hydrate this array from real local scan history.
const INITIAL_SCAN_HISTORY: ScanRecord[] = [];

function App() {
  const [activeRoute, setActiveRoute] = useState<PageRoute>('dashboard');
  const [previousRoute, setPreviousRoute] =
    useState<Exclude<PageRoute, 'settings'>>('dashboard');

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
            recentScans={INITIAL_SCAN_HISTORY}
            onViewHistory={() => navigateTo('history')}
          />
        )}
        {activeRoute === 'history' && (
          <History
            items={INITIAL_SCAN_HISTORY}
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
