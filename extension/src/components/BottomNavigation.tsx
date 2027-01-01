import { History, Settings, Shield } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { PageRoute } from '../types';

interface NavItem {
  id: PageRoute;
  label: string;
  icon: LucideIcon;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: Shield },
  { id: 'history', label: 'History', icon: History },
  { id: 'settings', label: 'Settings', icon: Settings },
];

interface BottomNavigationProps {
  activeRoute: PageRoute;
  onSelectRoute: (route: PageRoute) => void;
}

export function BottomNavigation({
  activeRoute,
  onSelectRoute,
}: BottomNavigationProps) {
  return (
    <nav className="bottom-nav" aria-label="Primary navigation">
      {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
        const isActive = activeRoute === id;
        return (
          <button
            key={id}
            type="button"
            className="nav-item"
            onClick={() => onSelectRoute(id)}
            aria-current={isActive ? 'page' : undefined}
          >
            <Icon
              size={16}
              strokeWidth={isActive ? 2 : 1.65}
              aria-hidden="true"
            />
            <span>{label}</span>
          </button>
        );
      })}
    </nav>
  );
}
