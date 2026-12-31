"""Adapter for generic CSV files with message, label and (optional) category columns."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from ..labels import build_label_map
from ..schema import SOURCE_GENERIC_CSV
from .base import (
    AdapterResult,
    DatasetAdapter,
    read_csv_file,
    records_to_frame,
    resolve_column,
)


class GenericCSVAdapter(DatasetAdapter):
    """Ingest a CSV with ``message``, ``label`` and optional ``category`` columns.

    Column names are matched case-insensitively. Default aliases:

    * message: ``message``, ``text``, ``content``, ``body``, ``sms``
    * label: ``label``, ``target``, ``class``
    * category: ``category``, ``type`` (optional; defaults to ``uncategorized``)

    Explicit column names can be supplied to override the aliases. Raw labels
    are preserved in ``raw_label``; ``spam`` is not mapped unless the caller
    supplies an explicit ``label_overrides`` entry.
    """

    name = "generic_csv"
    source = SOURCE_GENERIC_CSV
    MESSAGE_ALIASES = ("message", "text", "content", "body", "sms")
    LABEL_ALIASES = ("label", "target", "class")
    CATEGORY_ALIASES = ("category", "type")

    def load(
        self,
        path: str | Path,
        *,
        message_column: str | None = None,
        label_column: str | None = None,
        category_column: str | None = None,
        label_overrides: Mapping[str, int] | None = None,
        **_: Any,
    ) -> AdapterResult:
        file_path = Path(path)
        df = read_csv_file(file_path, sep=",", header=0, allowed_suffixes=(".csv",))
        columns = list(df.columns)
        msg_col = resolve_column(
            columns, explicit=message_column, aliases=self.MESSAGE_ALIASES, required=True, role="message"
        )
        lbl_col = resolve_column(
            columns, explicit=label_column, aliases=self.LABEL_ALIASES, required=True, role="label"
        )
        cat_col = resolve_column(
            columns, explicit=category_column, aliases=self.CATEGORY_ALIASES, required=False, role="category"
        )
        assert msg_col is not None and lbl_col is not None  # required=True above

        messages = df[msg_col].tolist()
        labels = df[lbl_col].tolist()
        categories = df[cat_col].tolist() if cat_col is not None else [""] * len(df)
        records = [
            {
                "message": message,
                "raw_label": label,
                "category": category,
                "source": self.source,
                "source_id": f"row:{index}",
                "source_file": file_path.name,
                "row_number": index,
            }
            for index, (message, label, category) in enumerate(
                zip(messages, labels, categories), start=1
            )
        ]
        label_map = build_label_map(label_overrides)
        return AdapterResult(
            name=self.name,
            source=self.source,
            raw=records_to_frame(records),
            label_map=label_map,
            label_notes=(
                "Generic CSV labels are mapped with the default alias set "
                "(scam/fraud/fake/1 -> 1; legit/legitimate/ham/benign/safe/real/0 -> 0). "
                "'spam' is not mapped by default; explicit --label-map overrides are "
                "applied only when supplied by the caller."
            ),
            metadata={
                "columns": {"message": msg_col, "label": lbl_col, "category": cat_col},
                "label_overrides": {
                    str(k).strip().lower(): int(v) for k, v in (label_overrides or {}).items()
                },
                "rows_read": len(df),
            },
            input_rows=len(df),
        )
