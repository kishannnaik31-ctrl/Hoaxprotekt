"""Dataset adapter registry."""
from __future__ import annotations

from ..errors import DataValidationError
from .base import AdapterResult, DatasetAdapter
from .fake_jobs import FakeJobAdapter
from .generic_csv import GenericCSVAdapter
from .india_sms import IndiaSmsAdapter
from .mendeley_phishing import MendeleyPhishingAdapter
from .uci_sms import UCISmsSpamAdapter

ADAPTERS: dict[str, type[DatasetAdapter]] = {
    GenericCSVAdapter.name: GenericCSVAdapter,
    UCISmsSpamAdapter.name: UCISmsSpamAdapter,
    FakeJobAdapter.name: FakeJobAdapter,
    MendeleyPhishingAdapter.name: MendeleyPhishingAdapter,
    IndiaSmsAdapter.name: IndiaSmsAdapter,
}
SOURCE_CHOICES: tuple[str, ...] = tuple(ADAPTERS)

# Adapters that expose the shared SMS spam/ham label policy.
SMS_POLICY_SOURCES: tuple[str, ...] = (
    UCISmsSpamAdapter.name,
    IndiaSmsAdapter.name,
    MendeleyPhishingAdapter.name,
)


def get_adapter(source: str) -> DatasetAdapter:
    """Return a fresh adapter instance for a registered source name."""
    try:
        adapter_cls = ADAPTERS[source]
    except KeyError as exc:
        raise DataValidationError(
            f"Unknown source adapter {source!r}; choose one of: {', '.join(ADAPTERS)}"
        ) from exc
    return adapter_cls()


__all__ = [
    "ADAPTERS",
    "SMS_POLICY_SOURCES",
    "SOURCE_CHOICES",
    "AdapterResult",
    "DatasetAdapter",
    "FakeJobAdapter",
    "GenericCSVAdapter",
    "IndiaSmsAdapter",
    "MendeleyPhishingAdapter",
    "UCISmsSpamAdapter",
    "get_adapter",
]
