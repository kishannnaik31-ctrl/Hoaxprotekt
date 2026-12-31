"""Adapter for fake-job-posting datasets.

Targets the common Kaggle "Real / Fake Job Posting Prediction" layout
(``fake_job_postings.csv``): one row per posting, text split across
``title``, ``company_profile``, ``description``, ``requirements`` and
``benefits``, with a binary ``fraudulent`` column.

The canonical ``message`` is composed deterministically from the non-empty
values of the chosen text columns, in order, joined with a blank line. Labels
come from the source ``fraudulent`` column (1 -> scam, 0 -> legitimate) and are
source-provided; the AI engine does not independently validate them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from ..errors import DataValidationError
from ..labels import build_label_map
from ..schema import DEFAULT_CATEGORY, SOURCE_FAKE_JOBS
from .base import (
    AdapterResult,
    DatasetAdapter,
    column_lookup,
    read_csv_file,
    records_to_frame,
    resolve_column,
)

DEFAULT_TEXT_COLUMNS: tuple[str, ...] = (
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
)
_LABEL_ALIASES = ("fraudulent", "label", "target", "class")


def compose_job_message(row: Mapping[str, str], text_columns: Sequence[str]) -> str:
    """Join non-empty text columns with a blank line, preserving column order."""
    parts = [str(row.get(col, "")).strip() for col in text_columns]
    return "\n\n".join(part for part in parts if part)


class FakeJobAdapter(DatasetAdapter):
    """Ingest a fake-job posting CSV into the canonical raw schema."""

    name = "fake_jobs"
    source = SOURCE_FAKE_JOBS

    def load(
        self,
        path: str | Path,
        *,
        label_column: str | None = None,
        text_columns: Sequence[str] | None = None,
        category_column: str | None = None,
        default_category: str = "job_posting",
        label_overrides: Mapping[str, int] | None = None,
        **_: Any,
    ) -> AdapterResult:
        file_path = Path(path)
        df = read_csv_file(file_path, sep=",", header=0, allowed_suffixes=(".csv",))
        columns = list(df.columns)
        lookup = column_lookup(columns)
        lbl_col = resolve_column(
            columns, explicit=label_column, aliases=_LABEL_ALIASES, required=True, role="label"
        )
        assert lbl_col is not None

        if text_columns is not None:
            requested = [str(c).strip() for c in text_columns if str(c).strip()]
            if not requested:
                raise DataValidationError("text_columns must name at least one column")
            chosen_cols: list[str] = []
            for col in requested:
                resolved = resolve_column(columns, explicit=col, required=True, role="text")
                assert resolved is not None
                if resolved not in chosen_cols:
                    chosen_cols.append(resolved)
        else:
            chosen_cols = [lookup[name] for name in DEFAULT_TEXT_COLUMNS if name in lookup]
            if not chosen_cols:
                raise DataValidationError(
                    "No default fake-job text columns were found. Expected one of "
                    f"{list(DEFAULT_TEXT_COLUMNS)} or pass --text-columns explicitly. "
                    f"Available columns: {columns}"
                )

        cat_col = resolve_column(
            columns, explicit=category_column, aliases=(), required=False, role="category"
        )
        fallback_category = (
            str(default_category).strip() if default_category is not None else ""
        ) or DEFAULT_CATEGORY
        job_id_col = lookup.get("job_id")
        labels = df[lbl_col].tolist()

        records = []
        for position in range(len(df)):
            row_values = {col: df[col].iat[position] for col in chosen_cols}
            message = compose_job_message(row_values, chosen_cols)
            raw_label = labels[position]
            if cat_col is not None:
                category = df[cat_col].iat[position]
            else:
                category = fallback_category
            job_id = ""
            if job_id_col is not None:
                job_id = str(df[job_id_col].iat[position]).strip()
            records.append(
                {
                    "message": message,
                    "raw_label": raw_label,
                    "category": category,
                    "source": self.source,
                    "source_id": job_id or f"row:{position + 1}",
                    "source_file": file_path.name,
                    "row_number": position + 1,
                }
            )

        label_map = build_label_map(label_overrides)
        return AdapterResult(
            name=self.name,
            source=self.source,
            raw=records_to_frame(records),
            label_map=label_map,
            label_notes=(
                "Fake-job labels come from the source 'fraudulent' column: 1 -> scam (1), "
                "0 -> legitimate (0). Labels are source-provided and have not been "
                "independently validated by the AI engine."
            ),
            metadata={
                "columns": {
                    "label": lbl_col,
                    "text": chosen_cols,
                    "category": cat_col,
                    "job_id": job_id_col,
                },
                "default_category": fallback_category,
                "message_composition": "non-empty text columns joined with a blank line in the listed order",
                "label_overrides": {
                    str(k).strip().lower(): int(v) for k, v in (label_overrides or {}).items()
                },
                "rows_read": len(df),
            },
            input_rows=len(df),
        )
