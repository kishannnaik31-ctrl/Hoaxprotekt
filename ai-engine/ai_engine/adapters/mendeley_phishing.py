"""Adapter for the Mendeley SMS Phishing dataset (``Dataset_5971.csv``).

The CSV has columns ``LABEL``, ``TEXT``, ``URL``, ``EMAIL`` and ``PHONE``. The
canonical ``message`` is the ``TEXT`` column only; the indicator columns are
left untouched in the source file (they are listed in report metadata as
ignored columns).

Label policy (shared SMS rule, see ``sms_common``):

* ``ham`` -> 0 (legitimate);
* ``smishing`` (any casing) -> 1 (SMS phishing = scam-positive);
* ``spam`` (any casing) -> ambiguous ordinary spam: excluded by default, or
  explicitly mapped to 0 with ``spam_policy="negative"``; never mapped to 1;
* any other raw label is unmapped and excluded by the pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..schema import DEFAULT_CATEGORY, SOURCE_MENDELEY_PHISHING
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


class MendeleyPhishingAdapter(DatasetAdapter):
    """Ingest the Mendeley SMS phishing dataset CSV."""

    name = "mendeley_phishing"
    source = SOURCE_MENDELEY_PHISHING
    MESSAGE_ALIASES = ("text", "message", "msg", "body", "content", "sms")
    LABEL_ALIASES = ("label", "class", "target", "v1")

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
        ignored_columns = [col for col in columns if col not in (msg_col, lbl_col)]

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
        label_map = build_sms_label_map(spam_policy, positive_overrides={"smishing": 1})
        metadata: dict[str, Any] = {
            "columns": {"label": lbl_col, "message": msg_col},
            "ignored_columns": ignored_columns,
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
                dataset_note=(
                    "Mendeley SMS phishing labels: smishing -> 1 (phishing), "
                    "ham -> 0 (legitimate)."
                ),
                spam_policy=spam_policy,
                ambiguous_description="ordinary advertising spam is separate from smishing",
            ),
            metadata=metadata,
            input_rows=len(df),
        )
