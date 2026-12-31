"""Shared adapter utilities: validated file reading, column resolution, raw frames."""
from __future__ import annotations

import csv
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Iterable, Mapping, Sequence

import pandas as pd

from ..errors import DataValidationError
from ..schema import RAW_COLUMNS


@dataclass
class AdapterResult:
    """Output of a dataset adapter before cleaning and splitting."""

    name: str
    source: str
    raw: pd.DataFrame
    label_map: dict[str, int]
    label_notes: str
    metadata: dict[str, Any] = field(default_factory=dict)
    input_rows: int = 0


class DatasetAdapter(ABC):
    """Interface implemented by all dataset adapters."""

    name: ClassVar[str]
    source: ClassVar[str]

    @abstractmethod
    def load(self, path: str | Path, **options: Any) -> AdapterResult:
        """Load a source file into the canonical raw schema."""


def validate_input_file(
    path: str | Path, *, allowed_suffixes: Sequence[str] | None = None
) -> Path:
    """Validate that ``path`` is an existing, non-empty file with an allowed suffix."""
    file_path = Path(path)
    if not file_path.exists():
        raise DataValidationError(f"Input file not found: {file_path}")
    if not file_path.is_file():
        raise DataValidationError(f"Input path is not a file: {file_path}")
    if allowed_suffixes is not None and file_path.suffix.lower() not in allowed_suffixes:
        allowed = ", ".join(repr(s) for s in allowed_suffixes)
        raise DataValidationError(
            f"Unsupported file type {file_path.suffix!r} for {file_path.name}; "
            f"expected one of {allowed}"
        )
    if file_path.stat().st_size == 0:
        raise DataValidationError(f"Input file is empty: {file_path}")
    return file_path


def read_csv_file(
    path: str | Path,
    *,
    sep: str = ",",
    header: int | None = 0,
    names: Sequence[str] | None = None,
    quoting: int = csv.QUOTE_MINIMAL,
    allowed_suffixes: Sequence[str] | None = (".csv",),
) -> pd.DataFrame:
    """Read a delimited text file strictly and return every cell as a string.

    Header names are stripped. Missing cells become empty strings (never NaN),
    so literal values such as "NA" are preserved. Raises DataValidationError
    for missing/empty files and parse errors.
    """
    file_path = validate_input_file(path, allowed_suffixes=allowed_suffixes)
    try:
        df = pd.read_csv(
            file_path,
            sep=sep,
            header=header,
            names=names,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            quoting=quoting,
            engine="python",
            index_col=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(
            f"Input file contains no readable rows: {file_path.name}"
        ) from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Could not parse {file_path.name}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DataValidationError(
            f"{file_path.name} is not valid UTF-8 text: {exc}"
        ) from exc
    except OSError as exc:
        raise DataValidationError(f"Could not read {file_path.name}: {exc}") from exc
    if header in (0, "infer"):
        df.columns = [str(col).strip() for col in df.columns]
    if df.empty:
        raise DataValidationError(
            f"Input file contains a header but no data rows: {file_path.name}"
        )
    return df


def column_lookup(columns: Iterable[object]) -> dict[str, str]:
    """Map stripped lower-case column names to their actual column name."""
    lookup: dict[str, str] = {}
    for col in columns:
        lookup.setdefault(str(col).strip().lower(), str(col))
    return lookup


def resolve_column(
    columns: Iterable[object],
    *,
    explicit: str | None = None,
    aliases: Sequence[str] = (),
    required: bool = False,
    role: str = "column",
) -> str | None:
    """Resolve a column by explicit name (case-insensitive) or alias priority."""
    column_list = [str(c) for c in columns]
    lookup = column_lookup(column_list)
    if explicit is not None and str(explicit).strip() != "":
        key = str(explicit).strip().lower()
        if key not in lookup:
            raise DataValidationError(
                f"{role.capitalize()} column {explicit!r} not found. "
                f"Available columns: {column_list}"
            )
        return lookup[key]
    for alias in aliases:
        key = alias.lower()
        if key in lookup:
            return lookup[key]
    if required:
        expected = ", ".join(repr(a) for a in aliases)
        raise DataValidationError(
            f"Could not find a {role} column (expected one of: {expected}). "
            f"Available columns: {column_list}"
        )
    return None


def records_to_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a raw-columns DataFrame with string cells and integer row numbers."""
    rows: list[dict[str, Any]] = []
    for record in records:
        rows.append(
            {
                "message": "" if record.get("message") is None else str(record.get("message")),
                "raw_label": "" if record.get("raw_label") is None else str(record.get("raw_label")),
                "category": "" if record.get("category") is None else str(record.get("category")),
                "source": str(record.get("source", "")),
                "source_id": str(record.get("source_id", "")),
                "source_file": str(record.get("source_file", "")),
                "row_number": int(record.get("row_number", 0)),
            }
        )
    frame = pd.DataFrame(rows, columns=list(RAW_COLUMNS))
    if frame.empty:
        frame["row_number"] = pd.Series(dtype="int64")
    else:
        frame["row_number"] = frame["row_number"].astype("int64")
    return frame
