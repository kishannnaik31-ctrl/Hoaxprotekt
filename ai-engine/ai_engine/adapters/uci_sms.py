"""Adapter for the UCI SMS Spam Collection (public SMS corpus).

Accepted on-disk layouts
------------------------
* original ``SMSSpamCollection`` file: tab-separated, no header, columns label + text;
* CSV export with a header row (for example ``v1,v2`` or ``label,message``).

Label policy
------------
``ham`` is a non-spam consumer message and is used as a negative (0) proxy.
``spam`` mixes ordinary advertising with fraudulent messages, so it is NOT
treated as scam automatically (see ``sms_common``):

* ``spam_policy="exclude"`` (default): rows labelled ``spam`` are excluded and
  reported as unmapped labels.
* ``spam_policy="negative"``: rows labelled ``spam`` become label 0 (non-scam).
  This is an explicit opt-in and this adapter never maps ``spam`` to label 1.

Because the corpus has no positive (scam) label under this policy, it cannot be
used alone to train a binary scam classifier; it contributes negative examples
in a merged dataset.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..errors import DataValidationError
from ..schema import DEFAULT_CATEGORY, SOURCE_UCI_SMS
from .base import (
    AdapterResult,
    DatasetAdapter,
    read_csv_file,
    records_to_frame,
    resolve_column,
    validate_input_file,
)
from .sms_common import (
    AMBIGUOUS_SMS_LABELS,
    SPAM_POLICIES,
    build_sms_label_map,
    spam_policy_notes,
    validate_spam_policy,
)

_HEADER_LABEL_NAMES = {"label", "v1", "class", "target"}
_HEADER_MESSAGE_NAMES = {"message", "v2", "text", "sms", "content"}
_LABEL_ALIASES = ("label", "v1", "class", "target")
_MESSAGE_ALIASES = ("message", "v2", "text", "sms", "content")


class UCISmsSpamAdapter(DatasetAdapter):
    """Ingest the UCI SMS Spam Collection with an explicit spam-label policy."""

    name = "uci_sms"
    source = SOURCE_UCI_SMS

    @staticmethod
    def _detect_layout(file_path: Path) -> tuple[str, bool]:
        """Return ``(delimiter, has_header)`` from the first line of the file."""
        try:
            with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
                first_line = handle.readline()
        except UnicodeDecodeError as exc:
            raise DataValidationError(
                f"{file_path.name} is not valid UTF-8 text: {exc}"
            ) from exc
        except OSError as exc:
            raise DataValidationError(f"Could not read {file_path.name}: {exc}") from exc
        if not first_line.strip():
            raise DataValidationError(
                f"First line of {file_path.name} is empty; cannot detect layout"
            )
        if "\t" in first_line:
            delimiter = "\t"
        elif "," in first_line:
            delimiter = ","
        else:
            raise DataValidationError(
                f"Could not detect a tab or comma delimiter in {file_path.name}; "
                "expected the raw UCI SMSSpamCollection file or a 2-column CSV"
            )
        try:
            header_cells = [
                cell.strip().lower()
                for cell in next(csv.reader([first_line], delimiter=delimiter))
            ]
        except (csv.Error, StopIteration) as exc:
            raise DataValidationError(
                f"Could not parse the first line of {file_path.name}: {exc}"
            ) from exc
        header_tokens = _HEADER_LABEL_NAMES | _HEADER_MESSAGE_NAMES
        has_header = any(cell in header_tokens for cell in header_cells[:2])
        return delimiter, has_header

    def load(
        self,
        path: str | Path,
        *,
        spam_policy: str = "exclude",
        category: str = DEFAULT_CATEGORY,
        **_: Any,
    ) -> AdapterResult:
        validate_spam_policy(spam_policy)
        category_text = str(category).strip() if category is not None else ""
        file_path = validate_input_file(
            path,
            allowed_suffixes=(".csv", ".tsv", ".txt", ".smsspamcollection", ""),
        )
        delimiter, has_header = self._detect_layout(file_path)
        quoting = csv.QUOTE_NONE if delimiter == "\t" else csv.QUOTE_MINIMAL
        if has_header:
            df = read_csv_file(
                file_path,
                sep=delimiter,
                header=0,
                quoting=quoting,
                allowed_suffixes=None,
            )
            lbl_col = resolve_column(
                df.columns, aliases=_LABEL_ALIASES, required=True, role="label"
            )
            msg_col = resolve_column(
                df.columns, aliases=_MESSAGE_ALIASES, required=True, role="message"
            )
            assert lbl_col is not None and msg_col is not None
        else:
            df = read_csv_file(
                file_path,
                sep=delimiter,
                header=None,
                names=["label", "message"],
                quoting=quoting,
                allowed_suffixes=None,
            )
            lbl_col, msg_col = "label", "message"

        labels = df[lbl_col].tolist()
        messages = df[msg_col].tolist()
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
            "delimiter": "tab" if delimiter == "\t" else "comma",
            "header": has_header,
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
                dataset_note="UCI SMS labels: ham -> 0 (non-spam negative proxy).",
                spam_policy=spam_policy,
                ambiguous_description="it mixes ordinary advertising with fraud",
            ),
            metadata=metadata,
            input_rows=len(df),
        )


__all__ = ["SPAM_POLICIES", "UCISmsSpamAdapter"]
