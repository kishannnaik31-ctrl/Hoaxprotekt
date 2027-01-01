(() => {
  if (window.__hoaxprotektContentLoaded) {
    return;
  }
  window.__hoaxprotektContentLoaded = true;

  console.log('[Hoaxprotekt] Content script loaded on:', window.location.href);

  // Foundation for future automatic scanning and message handling.
  chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
    if (message?.type === 'HOAXPROTEKT_PING') {
      sendResponse({ ok: true, url: window.location.href });
    }
  });
})();
