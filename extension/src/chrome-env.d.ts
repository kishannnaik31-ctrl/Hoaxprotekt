declare namespace chrome {
  namespace runtime {
    interface InstalledDetails {
      reason: string;
    }

    interface MessageSender {
      tab?: tabs.Tab;
      url?: string;
    }

    const onInstalled: {
      addListener(callback: (details: InstalledDetails) => void): void;
    };

    const onMessage: {
      addListener(
        callback: (
          message: unknown,
          sender: MessageSender,
          sendResponse: (response?: unknown) => void,
        ) => boolean | void,
      ): void;
    };

    function sendMessage<T = unknown>(message: unknown): Promise<T>;
  }

  namespace tabs {
    interface Tab {
      id?: number;
      windowId?: number;
      url?: string;
    }
  }

  namespace action {
    interface OpenPopupOptions {
      windowId?: number;
    }

    function openPopup(options?: OpenPopupOptions): Promise<void>;
  }

  namespace contextMenus {
    interface CreateProperties {
      id: string;
      title: string;
      contexts: string[];
    }

    interface OnClickData {
      menuItemId: string | number;
      selectionText?: string;
      pageUrl?: string;
    }

    function removeAll(callback?: () => void): void;
    function create(properties: CreateProperties): void;

    const onClicked: {
      addListener(callback: (info: OnClickData, tab?: tabs.Tab) => void): void;
    };
  }

  namespace storage {
    const local: {
      get(
        keys: string | string[],
      ): Promise<Record<string, unknown>>;
      set(items: Record<string, unknown>): Promise<void>;
      remove(keys: string | string[]): Promise<void>;
    };
  }
}
