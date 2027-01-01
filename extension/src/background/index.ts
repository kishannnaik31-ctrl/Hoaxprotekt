import {
  ApiError,
  HoaxprotektApiClient,
  clearClientCredentials,
  getClientCredentials,
  saveClientCredentials,
  toClientConfigSummary,
  type ClientConfigSummary,
} from '../api/index.ts';
import {
  MODEL_LIFECYCLE_KEYS,
  activateApprovedCandidate,
  approveModelCandidate,
  createModelMeta,
  discardModelCandidate,
  getActiveModelMeta,
  getModelCandidate,
  getStoredPreviousModel,
  rollbackToPreviousModel,
  saveModelCandidate,
  type ModelStorage,
  type StoredModelMeta,
} from '../ai/modelLifecycle.ts';
import {
  BACKEND_BASE_URL,
  MAX_SCAN_HISTORY,
  isSupportedPageUrl,
  toCandidateSummary,
  toPreviousModelSummary,
  toStoredScanOutcome,
  type ExtensionStateSnapshot,
  type ModelCandidateSummary,
  type ModelStatusSummary,
  type PreviousModelSummary,
  type RuntimeMessage,
  type SerializedExtensionError,
  type StoredScanOutcome,
} from '../ai/scanService.ts';
import { HoaxprotektModelRunner, ScanError } from '../ai/tfjsRuntime.ts';

const SCAN_MENU_ID = 'scan-with-hoaxprotekt';

const STORAGE_KEYS = {
  MODEL_BUNDLE: 'hoaxprotekt_model_bundle',
  LATEST_RESULT: 'hoaxprotekt_latest_result',
  LATEST_ERROR: 'hoaxprotekt_latest_error',
  SCAN_HISTORY: 'hoaxprotekt_scan_history',
} as const;

/**
 * Single backend API client instance inside the MV3 background service worker.
 * All backend requests originate here (backend has no CORS support).
 */
const apiClient = new HoaxprotektApiClient({
  baseUrl: BACKEND_BASE_URL,
});

const modelRunner = new HoaxprotektModelRunner();

const chromeStorageAdapter: ModelStorage = {
  get: (keys) => chrome.storage.local.get(keys),
  set: (items) => chrome.storage.local.set(items),
  remove: (keys) => chrome.storage.local.remove(keys),
};

let latestCandidateError: string | null = null;
let latestClientConfigError: string | null = null;

function getModelStatusSummary(meta: StoredModelMeta | null): ModelStatusSummary {
  const bundle = modelRunner.getLoadedBundle();
  if (!bundle) {
    return {
      loaded: false,
      round: null,
      threshold: null,
      featureSpecVersion: null,
      createdBy: null,
      source: null,
      activatedAt: null,
    };
  }
  return {
    loaded: true,
    round: bundle.metadata.round,
    threshold: bundle.threshold,
    featureSpecVersion: bundle.feature_spec_version,
    createdBy: bundle.metadata.created_by,
    source: meta?.source ?? null,
    activatedAt: meta?.activatedAt ?? null,
  };
}

function toSerializedError(err: unknown): SerializedExtensionError {
  if (err instanceof ApiError) {
    return {
      code: err.code,
      title: err.userTitle,
      message: err.userMessage,
      isTemporary: err.isTemporary,
      canCheckAvailability:
        err.reason === 'MODEL_NOT_INITIALIZED' ||
        err.reason === 'NETWORK_ERROR',
    };
  }

  if (err instanceof ScanError) {
    const titles: Record<ScanError['code'], string> = {
      EMPTY_SELECTION: 'No text selected',
      INVALID_INPUT: 'Invalid input',
      MODEL_NOT_LOADED: 'Model not available',
      INVALID_BUNDLE: 'Invalid model bundle',
      INFERENCE_FAILED: 'Scan failed',
    };
    return {
      code: err.code,
      title: titles[err.code],
      message: err.message,
      isTemporary: err.code === 'MODEL_NOT_LOADED',
      canCheckAvailability: err.code === 'MODEL_NOT_LOADED',
    };
  }

  return {
    code: 'UNKNOWN_ERROR',
    title: 'Scan failed',
    message: 'An unexpected error occurred while processing the scan.',
    isTemporary: false,
    canCheckAvailability: false,
  };
}

async function readState(): Promise<ExtensionStateSnapshot> {
  const stored = await chrome.storage.local.get([
    STORAGE_KEYS.LATEST_RESULT,
    STORAGE_KEYS.LATEST_ERROR,
    STORAGE_KEYS.SCAN_HISTORY,
  ]);

  let modelCandidate: ModelCandidateSummary | null = null;
  let previousModel: PreviousModelSummary | null = null;
  let clientConfig: ClientConfigSummary = { configured: false, clientId: null };
  let candidateError = latestCandidateError;
  let clientConfigError = latestClientConfigError;

  const activeMeta = await getActiveModelMeta(chromeStorageAdapter);

  try {
    const credentials = await getClientCredentials(chromeStorageAdapter);
    apiClient.setClientCredentials(credentials);
    clientConfig = toClientConfigSummary(credentials);
  } catch (err) {
    apiClient.setClientCredentials(null);
    clientConfig = { configured: false, clientId: null };
    clientConfigError =
      err instanceof Error
        ? err.message
        : 'Stored client credentials are invalid.';
  }

  try {
    const candidate = await getModelCandidate(chromeStorageAdapter);
    modelCandidate = toCandidateSummary(candidate);
  } catch (err) {
    modelCandidate = null;
    candidateError =
      err instanceof Error
        ? err.message
        : 'Stored candidate model failed validation.';
  }

  try {
    const previous = await getStoredPreviousModel(chromeStorageAdapter);
    previousModel = toPreviousModelSummary(previous);
  } catch (err) {
    previousModel = null;
    if (!candidateError) {
      candidateError =
        err instanceof Error
          ? err.message
          : 'Stored previous model failed validation.';
    }
  }

  const latestResult =
    (stored[STORAGE_KEYS.LATEST_RESULT] as StoredScanOutcome | undefined) ??
    null;
  const latestError =
    (stored[STORAGE_KEYS.LATEST_ERROR] as
      | SerializedExtensionError
      | undefined) ?? null;
  const history = Array.isArray(stored[STORAGE_KEYS.SCAN_HISTORY])
    ? (stored[STORAGE_KEYS.SCAN_HISTORY] as StoredScanOutcome[])
    : [];

  return {
    modelStatus: getModelStatusSummary(activeMeta),
    previousModel,
    modelCandidate,
    candidateError,
    clientConfig,
    clientConfigError,
    latestResult,
    latestError,
    history,
  };
}

async function saveError(error: SerializedExtensionError): Promise<void> {
  await chrome.storage.local.set({
    [STORAGE_KEYS.LATEST_ERROR]: error,
    [STORAGE_KEYS.LATEST_RESULT]: null,
  });
}

async function loadCachedBundleIfNeeded(): Promise<boolean> {
  if (modelRunner.isLoaded()) {
    return true;
  }

  const stored = await chrome.storage.local.get(STORAGE_KEYS.MODEL_BUNDLE);
  const rawBundle = stored[STORAGE_KEYS.MODEL_BUNDLE];
  if (rawBundle === undefined) {
    return false;
  }

  try {
    await modelRunner.loadBundle(rawBundle);
    return true;
  } catch {
    // Discard invalid cached bundle; never silently repair it.
    await chrome.storage.local.remove(STORAGE_KEYS.MODEL_BUNDLE);
    return false;
  }
}

async function refreshGlobalModel(): Promise<void> {
  // Never silently overwrite an explicitly activated local candidate model.
  const currentMeta = await getActiveModelMeta(chromeStorageAdapter);
  if (currentMeta?.source === 'local_candidate') {
    const hasActive = await loadCachedBundleIfNeeded();
    if (hasActive) {
      latestCandidateError =
        'Global model refresh skipped because a locally activated model is active. Roll back before applying a global update.';
      return;
    }
  }

  const rawBundle = await apiClient.getCurrentModel();
  const validated = await modelRunner.loadBundle(rawBundle);
  const meta = createModelMeta(validated, 'global');
  await chrome.storage.local.set({
    [STORAGE_KEYS.MODEL_BUNDLE]: validated,
    [MODEL_LIFECYCLE_KEYS.ACTIVE_META]: meta,
    [STORAGE_KEYS.LATEST_ERROR]: null,
  });
}

async function ensureModelLoaded(): Promise<void> {
  const hasCached = await loadCachedBundleIfNeeded();
  if (hasCached) {
    return;
  }
  await refreshGlobalModel();
}

async function openExtensionPopup(windowId?: number): Promise<void> {
  if (typeof chrome.action?.openPopup !== 'function') {
    console.warn('[Hoaxprotekt] chrome.action.openPopup is not available.');
    return;
  }

  try {
    await chrome.action.openPopup(
      typeof windowId === 'number' ? { windowId } : undefined,
    );
  } catch (err) {
    // Gracefully handle environments where popup opening is disallowed or unsupported.
    console.warn('[Hoaxprotekt] Could not open extension popup automatically.', {
      reason: err instanceof Error ? err.message : 'unknown',
    });
  }
}

async function handleContextMenuScan(
  info: chrome.contextMenus.OnClickData,
  tab?: chrome.tabs.Tab,
): Promise<void> {
  const pageUrl = info.pageUrl ?? tab?.url;
  if (!isSupportedPageUrl(pageUrl)) {
    await saveError({
      code: 'UNSUPPORTED_PAGE',
      title: 'Unsupported page',
      message:
        'Hoaxprotekt can only scan selected text on standard http:// or https:// webpages.',
      isTemporary: false,
      canCheckAvailability: false,
    });
    return;
  }

  const selectedText = typeof info.selectionText === 'string'
    ? info.selectionText
    : '';
  if (selectedText.trim().length === 0) {
    await saveError(
      toSerializedError(
        new ScanError(
          'EMPTY_SELECTION',
          'No text was selected. Highlight suspicious text on a webpage before scanning.',
        ),
      ),
    );
    return;
  }

  try {
    await ensureModelLoaded();
    const inferenceResult = await modelRunner.scanText(selectedText);
    const outcome = toStoredScanOutcome(inferenceResult, pageUrl);
    const state = await readState();
    const nextHistory = [outcome, ...state.history].slice(0, MAX_SCAN_HISTORY);

    await chrome.storage.local.set({
      [STORAGE_KEYS.LATEST_RESULT]: outcome,
      [STORAGE_KEYS.LATEST_ERROR]: null,
      [STORAGE_KEYS.SCAN_HISTORY]: nextHistory,
    });

    // Log only non-sensitive metadata; never log selected text or feature vectors.
    console.log('[Hoaxprotekt] Local scan completed.', {
      label: outcome.label,
      threshold: outcome.threshold,
      modelRound: outcome.modelRound,
      selectionLength: selectedText.trim().length,
    });

    await openExtensionPopup(tab?.windowId);
  } catch (err) {
    const serialized = toSerializedError(err);
    await saveError(serialized);
    console.warn('[Hoaxprotekt] Scan could not complete.', {
      code: serialized.code,
    });
  }
}

chrome.runtime.onInstalled.addListener((details) => {
  console.log(`[Hoaxprotekt] Extension ${details.reason}.`);

  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: SCAN_MENU_ID,
      title: 'Scan with Hoaxprotekt',
      contexts: ['selection'],
    });
  });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId !== SCAN_MENU_ID) {
    return;
  }
  void handleContextMenuScan(info, tab);
});

chrome.runtime.onMessage.addListener((rawMessage, _sender, sendResponse) => {
  const message = rawMessage as RuntimeMessage | undefined;
  if (!message || typeof message.type !== 'string') {
    return undefined;
  }

  if (message.type === 'HOAXPROTEKT_GET_STATE') {
    void (async () => {
      await loadCachedBundleIfNeeded();
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_REFRESH_MODEL') {
    void (async () => {
      try {
        await refreshGlobalModel();
      } catch (err) {
        await saveError(toSerializedError(err));
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_CLEAR_ERROR') {
    void (async () => {
      await chrome.storage.local.remove(STORAGE_KEYS.LATEST_ERROR);
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_CLEAR_RESULT') {
    void (async () => {
      await chrome.storage.local.remove(STORAGE_KEYS.LATEST_RESULT);
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_SAVE_CANDIDATE') {
    void (async () => {
      try {
        // Store validated candidate separately; never call modelRunner.loadBundle().
        await saveModelCandidate(chromeStorageAdapter, message.bundle);
        latestCandidateError = null;
      } catch (err) {
        latestCandidateError =
          err instanceof Error
            ? err.message
            : 'Candidate model bundle failed validation.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_APPROVE_CANDIDATE') {
    void (async () => {
      try {
        await approveModelCandidate(chromeStorageAdapter);
        latestCandidateError = null;
      } catch (err) {
        latestCandidateError =
          err instanceof Error
            ? err.message
            : 'Could not approve the candidate model.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_ACTIVATE_CANDIDATE') {
    void (async () => {
      try {
        await activateApprovedCandidate(chromeStorageAdapter, (bundle) =>
          modelRunner.loadBundle(bundle),
        );
        latestCandidateError = null;
      } catch (err) {
        latestCandidateError =
          err instanceof Error
            ? err.message
            : 'Could not activate the approved model.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_ROLLBACK_MODEL') {
    void (async () => {
      try {
        await rollbackToPreviousModel(chromeStorageAdapter, (bundle) =>
          modelRunner.loadBundle(bundle),
        );
        latestCandidateError = null;
      } catch (err) {
        latestCandidateError =
          err instanceof Error
            ? err.message
            : 'Could not roll back to the previous model.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_DISCARD_CANDIDATE') {
    void (async () => {
      try {
        // Removes only hoaxprotekt_candidate_model; never deletes the active model.
        await discardModelCandidate(chromeStorageAdapter);
        latestCandidateError = null;
      } catch (err) {
        latestCandidateError =
          err instanceof Error
            ? err.message
            : 'Could not discard the candidate model.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_SAVE_CLIENT_CREDENTIALS') {
    void (async () => {
      try {
        const { credentials } = await saveClientCredentials(
          chromeStorageAdapter,
          {
            clientId: message.clientId,
            clientToken: message.clientToken,
          },
        );
        apiClient.setClientCredentials(credentials);
        latestClientConfigError = null;
      } catch (err) {
        latestClientConfigError =
          err instanceof Error
            ? err.message
            : 'Could not save client credentials.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  if (message.type === 'HOAXPROTEKT_CLEAR_CLIENT_CREDENTIALS') {
    void (async () => {
      try {
        await clearClientCredentials(chromeStorageAdapter);
        apiClient.setClientCredentials(null);
        latestClientConfigError = null;
      } catch (err) {
        latestClientConfigError =
          err instanceof Error
            ? err.message
            : 'Could not clear client credentials.';
      }
      sendResponse(await readState());
    })();
    return true;
  }

  return undefined;
});
