import {
  validateClientCredentials,
  type ClientCredentials,
} from './client.ts';
import type { ModelStorage } from '../ai/modelLifecycle.ts';

export const CLIENT_CONFIG_STORAGE_KEY = 'hoaxprotekt_client_credentials';

export interface ClientConfigSummary {
  configured: boolean;
  clientId: string | null;
}

export function toClientConfigSummary(
  credentials: ClientCredentials | null,
): ClientConfigSummary {
  if (!credentials) {
    return { configured: false, clientId: null };
  }
  return {
    configured: true,
    clientId: credentials.clientId,
  };
}

/**
 * Validates and persists client credentials in chrome.storage.local.
 * NOTE: chrome.storage.local is not encrypted credential-vault storage.
 * Never logs or returns the raw bearer token in the summary.
 */
export async function saveClientCredentials(
  storage: ModelStorage,
  raw: ClientCredentials,
): Promise<{ credentials: ClientCredentials; summary: ClientConfigSummary }> {
  const credentials = validateClientCredentials(raw);
  await storage.set({
    [CLIENT_CONFIG_STORAGE_KEY]: credentials,
  });
  return {
    credentials,
    summary: toClientConfigSummary(credentials),
  };
}

/**
 * Retrieves and revalidates persisted client credentials after restart.
 * Returns null if none are stored.
 */
export async function getClientCredentials(
  storage: ModelStorage,
): Promise<ClientCredentials | null> {
  const stored = await storage.get(CLIENT_CONFIG_STORAGE_KEY);
  const raw = stored[CLIENT_CONFIG_STORAGE_KEY];
  if (raw === undefined) {
    return null;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new Error('Stored client credentials record is invalid.');
  }
  const record = raw as Record<string, unknown>;
  return validateClientCredentials({
    clientId: typeof record.clientId === 'string' ? record.clientId : '',
    clientToken:
      typeof record.clientToken === 'string' ? record.clientToken : '',
  });
}

/** Removes persisted client credentials from chrome.storage.local. */
export async function clearClientCredentials(
  storage: ModelStorage,
): Promise<void> {
  await storage.remove(CLIENT_CONFIG_STORAGE_KEY);
}
