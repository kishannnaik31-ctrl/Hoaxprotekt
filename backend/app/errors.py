"""API errors and the handlers that give them all the same JSON shape."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

# One bad kernel could otherwise produce 2048 separate error entries.
MAX_ERROR_DETAILS = 10


class ApiError(Exception):
    """An expected failure that is safe to describe to the client."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers
        self.content = {"code": code, "message": message, **extra}


def model_not_initialized() -> ApiError:
    """The error for anything that needs a global model before one exists."""
    return ApiError(
        503, "MODEL_NOT_INITIALIZED", "No trained global model is available yet."
    )


async def _handle_api_error(_: Request, error: ApiError) -> JSONResponse:
    return JSONResponse(
        error.content, status_code=error.status_code, headers=error.headers
    )


async def _handle_validation_error(
    _: Request, error: RequestValidationError
) -> JSONResponse:
    # Only the location and reason are returned. The submitted value is left out
    # because it may be private, and NaN cannot be written as valid JSON.
    problems = error.errors()
    if any(problem["type"] == "json_invalid" for problem in problems):
        content = {
            "code": "MALFORMED_JSON",
            "message": "The request body is not valid JSON.",
            "details": [],
        }
    else:
        content = {
            "code": "INVALID_REQUEST",
            "message": f"The request is invalid ({len(problems)} problem(s) found).",
            "details": [
                {
                    "field": ".".join(
                        str(part) for part in problem["loc"] if part != "body"
                    ),
                    "message": problem["msg"],
                }
                for problem in problems[:MAX_ERROR_DETAILS]
            ],
        }
    return JSONResponse(content, status_code=422)


async def _handle_http_exception(_: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse(
        {"code": f"HTTP_{error.status_code}", "message": str(error.detail)},
        status_code=error.status_code,
        headers=error.headers,
    )


async def _handle_unexpected_error(_: Request, __: Exception) -> JSONResponse:
    # The traceback still reaches the server log, but never the client.
    return JSONResponse(
        {"code": "INTERNAL_ERROR", "message": "An unexpected error occurred."},
        status_code=500,
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(HTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
