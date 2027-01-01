"""Application details, the agreed model contract and configurable settings."""

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# --- Application -------------------------------------------------------------

APP_NAME = "Hoaxprotekt Backend"
API_VERSION = "1.0.0"
APP_DESCRIPTION = (
    "Backend service for Hoaxprotekt (ScamShield), a privacy-preserving Chrome "
    "extension that helps students spot fraudulent internships, courses and "
    "certifications. Messages are analysed locally in the browser; this service "
    "receives numerical model updates and serves the global model. Accepted "
    "updates are queued until an operator aggregates the round."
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
CLIENT_ID_PATTERN = r"^[A-Za-z0-9._:-]+$"
CLIENT_ID_MAX_LENGTH = 64

# The round 0 model file that the AI team delivered.
INITIAL_MODEL_SHA256 = (
    "77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e"
)

# --- Settings ----------------------------------------------------------------

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _read_client_tokens(production: bool) -> dict[str, str]:
    """Read client_id=hash pairs. Errors never repeat a value: it may be secret."""
    variable, old = "HOAXPROTEKT_CLIENT_TOKENS", "HOAXPROTEKT_CLIENT_TOKEN_HASHES"
    text = os.environ.get(variable, "").strip()
    if not text:
        # The old variable does not say which client a token belongs to.
        if production and os.environ.get(old, "").strip():
            raise ValueError(f"{old} is no longer used. Set {variable} instead")
        return {}
    tokens: dict[str, str] = {}
    for pair in text.split(","):
        client_id, separator, token_hash = pair.partition("=")
        client_id = client_id.strip()
        if not separator:
            raise ValueError(f"{variable} must be client_id=hash pairs with commas")
        if client_id in tokens:
            raise ValueError(f"{variable} contains the same client_id twice")
        tokens[client_id] = token_hash.strip().lower()
    return tokens


def _read_hashes(variable: str) -> frozenset[str]:
    """Read a comma-separated list of token hashes."""
    parts = os.environ.get(variable, "").split(",")
    return frozenset(part.strip().lower() for part in parts if part.strip())


def _read_production() -> bool:
    """Read the environment name. On Render, production is the default."""
    default = "production" if os.environ.get("RENDER") else "development"
    name = os.environ.get("HOAXPROTEKT_ENVIRONMENT", "").strip().lower() or default
    if name not in ("development", "production"):
        raise ValueError(
            "HOAXPROTEKT_ENVIRONMENT must be 'development' or 'production'"
        )
    return name == "production"


def _read_time(variable: str) -> datetime | None:
    text = os.environ.get(variable, "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(
            f"{variable} must be a time such as 2027-01-31T18:00+05:30"
        ) from None


@dataclass(frozen=True)
class Settings:
    """Values that may differ between machines and test runs."""

    # Production needs PostgreSQL and never starts with an unexpected database.
    production: bool = False
    database_path: Path = BACKEND_DIR / "data" / "hoaxprotekt.db"
    # PostgreSQL, used instead of the SQLite file if set. It contains a password.
    database_url: str | None = field(default=None, repr=False)
    initial_model_path: Path = BACKEND_DIR / "models" / "initial_model.json"
    # None skips the check, which only tests with made-up models need.
    initial_model_sha256: str | None = INITIAL_MODEL_SHA256
    # In production, an empty database may only be set up before this time.
    first_install_until: datetime | None = None
    max_num_examples: int = 1000
    max_abs_weight: float = 100.0
    min_clients: int = 3
    # SHA-256 hashes of the accepted tokens. Without any, every request is refused.
    # Hidden from repr() so that they never reach a log. Each client ID has one token.
    client_tokens: Mapping[str, str] = field(default_factory=dict, repr=False)
    operator_token_hashes: frozenset[str] = field(default=frozenset(), repr=False)
    max_body_bytes: int = 128 * 1024
    # Requests per minute: POST per token, model and status GET per IP address.
    write_rate_limit: int = 10
    read_rate_limit: int = 60

    def __post_init__(self) -> None:
        if self.production and not self.database_url:
            raise ValueError(
                "production needs HOAXPROTEKT_DATABASE_URL. SQLite is never used there"
            )
        if self.initial_model_sha256 is None:
            if self.production:
                raise ValueError("production needs the SHA-256 of the initial model")
        elif not re.fullmatch("[0-9a-f]{64}", self.initial_model_sha256):
            raise ValueError("initial_model_sha256 is not a SHA-256 value")
        if self.first_install_until and self.first_install_until.tzinfo is None:
            raise ValueError("first_install_until needs a time zone, such as +05:30")
        if self.max_num_examples < 1:
            raise ValueError("max_num_examples must be at least 1")
        if not 0 < self.max_abs_weight < math.inf:
            raise ValueError("max_abs_weight must be a positive, finite number")
        if self.min_clients < 2:
            raise ValueError("min_clients must be at least 2")
        if min(self.max_body_bytes, self.write_rate_limit, self.read_rate_limit) < 1:
            raise ValueError("the size and rate limits must be at least 1")
        # Never repeat the value: it could be a real token pasted by mistake.
        client_hashes = set(self.client_tokens.values())
        for token_hash in client_hashes | self.operator_token_hashes:
            if not re.fullmatch("[0-9a-f]{64}", token_hash):
                raise ValueError("a token hash is not a SHA-256 value")
        for client_id in self.client_tokens:
            if len(client_id) > CLIENT_ID_MAX_LENGTH or not re.fullmatch(
                CLIENT_ID_PATTERN, client_id
            ):
                raise ValueError("a client token has an invalid client_id")
        if len(client_hashes) < len(self.client_tokens):
            raise ValueError("two client IDs must not share one token")
        if client_hashes & self.operator_token_hashes:
            raise ValueError("a client token must not also be an operator token")

    @classmethod
    def from_env(cls) -> "Settings":
        """Read HOAXPROTEKT_* environment variables, falling back to defaults."""
        production = _read_production()
        return cls(
            database_path=Path(
                os.environ.get("HOAXPROTEKT_DATABASE_PATH", cls.database_path)
            ),
            production=production,
            database_url=os.environ.get("HOAXPROTEKT_DATABASE_URL", "").strip() or None,
            initial_model_path=Path(
                os.environ.get("HOAXPROTEKT_INITIAL_MODEL_PATH", cls.initial_model_path)
            ),
            initial_model_sha256=(
                os.environ.get("HOAXPROTEKT_INITIAL_MODEL_SHA256", "").strip().lower()
                or INITIAL_MODEL_SHA256
            ),
            first_install_until=_read_time("HOAXPROTEKT_FIRST_INSTALL_UNTIL"),
            max_num_examples=int(
                os.environ.get("HOAXPROTEKT_MAX_NUM_EXAMPLES", cls.max_num_examples)
            ),
            max_abs_weight=float(
                os.environ.get("HOAXPROTEKT_MAX_ABS_WEIGHT", cls.max_abs_weight)
            ),
            min_clients=int(
                os.environ.get("HOAXPROTEKT_MIN_CLIENTS", cls.min_clients)
            ),
            client_tokens=_read_client_tokens(production),
            operator_token_hashes=_read_hashes("HOAXPROTEKT_OPERATOR_TOKEN_HASHES"),
            max_body_bytes=int(
                os.environ.get("HOAXPROTEKT_MAX_BODY_BYTES", cls.max_body_bytes)
            ),
            write_rate_limit=int(
                os.environ.get("HOAXPROTEKT_WRITE_RATE_LIMIT", cls.write_rate_limit)
            ),
            read_rate_limit=int(
                os.environ.get("HOAXPROTEKT_READ_RATE_LIMIT", cls.read_rate_limit)
            ),
        )
