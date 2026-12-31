const SCAN_MENU_ID = 'scan-with-hoaxprotekt';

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

  const selectedText = info.selectionText ? info.selectionText.trim() : '';

  console.log('[Hoaxprotekt] Context menu scan requested.', {
    tabId: tab?.id ?? null,
    pageUrl: info.pageUrl ?? tab?.url ?? null,
    selectionLength: selectedText.length,
  });

  // Future phase: pass selectedText to the scanning pipeline.
});
