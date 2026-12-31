"""Adapter for the India Spam SMS Classification dataset (``spam_ham_india.csv``).

The CSV has ``Msg`` (message text) and ``Label`` (``spam`` / ``ham``) columns.
Label policy follows the shared SMS rule (see ``sms_common``):

* ``ham`` -> 0 (non-spam negative proxy);
* ``spam`` -> excluded by default, or explicitly mapped to 0 with
  ``spam_policy="negative"``; never mapped to 1 automatically;
* any other raw label is unmapped and excluded by the pipeline.

Because this corpus has no positive (scam) label under this policy, it cannot be
used alone to train a binary scam classifier; it contributes negative examples
in a merged dataset.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema import DEFAULT_CATEGORY, SOURCE_INDIA_SMS
from .base import (
    AdapterResult,
    DatasetAdapter,
    read_csv_file,
    records_to_frame,
    resolve_column,
)
from .sms_common import (
    AMBIGUOUS_SMS_LABELS,
    build_sms_label_map,
    spam_policy_notes,
    validate_spam_policy,
)


class IndiaSmsAdapter(DatasetAdapter):
    """Ingest the India Spam SMS Classification CSV."""

    name = "india_sms"
    source = SOURCE_INDIA_SMS
    MESSAGE_ALIASES = ("msg", "message", "text", "content", "body", "sms")
    LABEL_ALIASES = ("label", "v1", "class", "target")

    def load(
        self,
        path: str | Path,
        *,
        spam_policy: str = "exclude",
        category: str = DEFAULT_CATEGORY,
        message_column: str | None = None,
        label_column: str | None = None,
        **_: Any,
    ) -> AdapterResult:
        validate_spam_policy(spam_policy)
        file_path = Path(path)
        df = read_csv_file(file_path, sep=",", header=0, allowed_suffixes=(".csv",))
        columns = list(df.columns)
        msg_col = resolve_column(
            columns, explicit=message_column, aliases=self.MESSAGE_ALIASES, required=True, role="message"
        )
        lbl_col = resolve_column(
            columns, explicit=label_column, aliases=self.LABEL_ALIASES, required=True, role="label"
        )
        assert msg_col is not None and lbl_col is not None
        category_text = str(category).strip() if category is not None else ""

        messages = df[msg_col].tolist()
        labels = df[lbl_col].tolist()
        records = [
            {
                "message": message,
                "raw_label": label,
                "category": category_text,
                "source": self.source,
                "source_id": f"row:{index}",
                "source_file": file_path.name,
                "row_number": index,
            }
            for index, (message, label) in enumerate(zip(messages, labels), start=1)
        ]
        label_map = build_sms_label_map(spam_policy)
        metadata: dict[str, Any] = {
            "columns": {"label": lbl_col, "message": msg_col},
            "spam_policy": spam_policy,
            "ambiguous_labels_excluded": list(AMBIGUOUS_SMS_LABELS) if spam_policy == "exclude" else [],
            "rows_read": len(df),
        }
        return AdapterResult(
            name=self.name,
            source=self.source,
            raw=records_to_frame(records),
            label_map=label_map,
            label_notes=spam_policy_notes(
                dataset_note="India SMS labels: ham -> 0 (non-spam negative proxy).",
                spam_policy=spam_policy,
                ambiguous_description="promotional SMS spam is not automatically a scam",
            ),
            metadata=metadata,
            input_rows=len(df),
        )
