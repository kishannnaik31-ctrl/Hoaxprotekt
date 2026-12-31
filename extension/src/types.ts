export type PageRoute = 'dashboard' | 'history' | 'settings';

export type ScanVerdict = 'low-risk' | 'caution' | 'high-risk';

export interface ScanRecord {
  id: string;
  excerpt: string;
  sourceUrl?: string;
  sourceDomain?: string;
  verdict: ScanVerdict;
  timestamp: string;
}
