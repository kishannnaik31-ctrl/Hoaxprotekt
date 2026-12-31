"""Checks that a well-formed update is compatible with the agreed model.

Types, sizes and finite numbers are checked by the schemas. The round and
duplicates are checked by the store, in the same transaction as the insert.
"""

from app.config import FEATURE_SPEC_VERSION, FORMAT_VERSION, MODEL_ID
from app.errors import ApiError
from app.schemas import UpdateRequest


def validate_compatibility(update: UpdateRequest, max_num_examples: int) -> None:
    """Raise a 422 error if the update cannot be used with the global model."""
    if update.format_version != FORMAT_VERSION:
        raise ApiError(
            422,
            "UNSUPPORTED_FORMAT_VERSION",
            f"format_version must be {FORMAT_VERSION}.",
        )
    if update.model_id != MODEL_ID:
        raise ApiError(422, "MODEL_MISMATCH", f"model_id must be '{MODEL_ID}'.")
    if update.feature_spec_version != FEATURE_SPEC_VERSION:
        raise ApiError(
            422,
            "FEATURE_SPEC_MISMATCH",
            f"feature_spec_version must be '{FEATURE_SPEC_VERSION}'.",
        )
    if update.num_examples > max_num_examples:
        raise ApiError(
            422,
            "NUM_EXAMPLES_TOO_LARGE",
            f"num_examples must not be greater than {max_num_examples}.",
        )
