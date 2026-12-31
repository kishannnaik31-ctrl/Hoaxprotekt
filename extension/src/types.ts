export type PageRoute = 'dashboard' | 'history' | 'settings';

export type ScanVerdict = 'low-risk' | 'caution' | 'high-risk';

export interface ScanRecord {
  id: string;
  excerpt: string;
  sourceUrl?: string;
  sourceDomain?: string;
  verdict: ScanVerdict;
  probability?: number;
  threshold?: number;
  label?: 0 | 1;
  modelRound?: number;
  timestamp: string;
}
