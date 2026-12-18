"""Domain errors translated to API responses by the FastAPI app."""
from __future__ import annotations

from typing import Any


class AppError(Exception):
    """An expected, user-facing error with an HTTP status."""

    def __init__(self, status_code: int, message: str, details: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.details = details


class ValidationAppError(AppError):
    def __init__(self, message: str, details: Any = None):
        super().__init__(422, message, details)


class NotFoundError(AppError):
    def __init__(self, message: str):
        super().__init__(404, message)


class ConflictError(AppError):
    def __init__(self, message: str, details: Any = None):
        super().__init__(409, message, details)


class ServiceUnavailableError(AppError):
    def __init__(self, message: str):
        super().__init__(503, message)
