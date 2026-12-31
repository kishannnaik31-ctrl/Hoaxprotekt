"""Custom exceptions for the Hoaxprotekt AI engine."""


class AIEngineError(Exception):
    """Base class for all AI engine errors."""


class DataValidationError(AIEngineError):
    """Raised when input data, files or configuration are invalid."""


class SplitError(AIEngineError):
    """Raised when a reproducible stratified split cannot be produced."""


class IngestionError(AIEngineError):
    """Raised when dataset ingestion cannot be completed."""
