"""Application details, the agreed model contract and configurable settings."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

# --- Application -------------------------------------------------------------

APP_NAME = "Hoaxprotekt Backend"
API_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Backend service for Hoaxprotekt (ScamShield), a privacy-preserving Chrome "
    "extension that helps students spot fraudulent internships, courses and "
    "certifications. Messages are analysed locally in the browser; this service "
    "receives numerical model updates and serves the global model. Accepted "
    "updates are only queued: aggregation is not implemented yet."
)

# --- Model contract agreed with the AI team ----------------------------------
# These values are fixed by the contract, so they are not configurable.

MODEL_ID = "hoaxprotekt-logreg-v1"
MODEL_TYPE = "logistic_regression"
MODEL_FORMAT = "hoaxprotekt.linear-model"
FORMAT_VERSION = 1
FEATURE_SPEC_VERSION = "hoaxprotekt-hash-v1"
FEATURE_DIMENSION = 2048
WEIGHT_DTYPE = "float32"

# --- Settings ----------------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Values that may differ between machines and test runs."""

    database_path: Path = BACKEND_DIR / "data" / "hoaxprotekt.db"
    initial_model_path: Path = BACKEND_DIR / "models" / "initial_model.json"
    max_num_examples: int = 1000
    max_abs_weight: float = 100.0

    def __post_init__(self) -> None:
        if self.max_num_examples < 1:
            raise ValueError("max_num_examples must be at least 1")
        if not 0 < self.max_abs_weight < math.inf:
            raise ValueError("max_abs_weight must be a positive, finite number")

    @classmethod
    def from_env(cls) -> "Settings":
        """Read HOAXPROTEKT_* environment variables, falling back to defaults."""
        return cls(
            database_path=Path(
                os.environ.get("HOAXPROTEKT_DATABASE_PATH", cls.database_path)
            ),
            initial_model_path=Path(
                os.environ.get("HOAXPROTEKT_INITIAL_MODEL_PATH", cls.initial_model_path)
            ),
            max_num_examples=int(
                os.environ.get("HOAXPROTEKT_MAX_NUM_EXAMPLES", cls.max_num_examples)
            ),
            max_abs_weight=float(
                os.environ.get("HOAXPROTEKT_MAX_ABS_WEIGHT", cls.max_abs_weight)
            ),
        )
