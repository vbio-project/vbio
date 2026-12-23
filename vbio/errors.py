"""Machine-readable error envelopes and semantic CLI exit codes for vBio."""
from __future__ import annotations

from typing import Any

from vbio.client import VBioClientError
from vbio.types import (
    ArmNotFoundError,
    EngineNotFoundError,
    LicenseAcceptanceRequiredError,
    UpstreamNotAvailableError,
)

EXIT_OK = 0
EXIT_RUNTIME = 1
EXIT_USAGE = 2
EXIT_LICENSE_REQUIRED = 3
EXIT_RESOURCE_UNAVAILABLE = 4
EXIT_SERVER_ERROR = 5


def classify_error(exc: BaseException) -> tuple[int, str, str, bool, dict[str, Any]]:
    """Map an exception to `(exit_code, code, hint, retryable, details)`."""
    if isinstance(exc, LicenseAcceptanceRequiredError):
        return (
            EXIT_LICENSE_REQUIRED,
            "LICENSE_REQUIRED",
            "Review the upstream license terms and URLs, obtain explicit user confirmation, "
            "and re-run with `--accept-license` (or `accept_license=True`).",
            True,
            {"artifacts": list(exc.artifacts)},
        )

    if isinstance(exc, UpstreamNotAvailableError):
        spec_dict = exc.spec.to_dict() if exc.spec is not None else None
        hint = (
            spec_dict.get("install_hint", "")
            if isinstance(spec_dict, dict) and spec_dict.get("install_hint")
            else "Install the official upstream reference implementation or run with `--fast` / `--exact`."
        )
        return (
            EXIT_RESOURCE_UNAVAILABLE,
            "UPSTREAM_UNAVAILABLE",
            hint,
            False,
            {"upstream": spec_dict} if spec_dict is not None else {},
        )

    if isinstance(exc, ArmNotFoundError):
        return (
            EXIT_USAGE,
            "ARM_NOT_FOUND",
            "Run `vbio arms` to see installed arms and pip install hints (e.g. `pip install \"vbio-core[prot]\"`).",
            False,
            {},
        )

    if isinstance(exc, EngineNotFoundError):
        return (
            EXIT_USAGE,
            "ENGINE_NOT_FOUND",
            "Run `vbio engines` to list available engine IDs across installed arms.",
            False,
            {},
        )

    if isinstance(exc, VBioClientError):
        retryable = exc.status in (408, 429, 502, 503, 504)
        return (
            EXIT_SERVER_ERROR,
            "SERVER_ERROR",
            "Verify `vbio serve` is running, check `--api-key` if HTTP 401/403, or inspect `/health`.",
            retryable,
            {"http_status": exc.status, "body": exc.body},
        )

    if isinstance(exc, PermissionError):
        return (
            EXIT_USAGE,
            "PERMISSION_DENIED",
            "Choose a path within an allowed directory (`--allow-read-root` / `--allow-write-root`) or disable `--read-only`.",
            False,
            {},
        )

    if isinstance(exc, FileNotFoundError):
        return (
            EXIT_RESOURCE_UNAVAILABLE,
            "RESOURCE_UNAVAILABLE",
            "Verify the input file path, native binary build, or run `vbio weights status`.",
            False,
            {},
        )

    if isinstance(exc, (ValueError, KeyError, ImportError)):
        return (
            EXIT_USAGE,
            "USAGE_ERROR",
            "Inspect `vbio schema` or `--help` for valid parameters and optional extras.",
            False,
            {},
        )

    return (
        EXIT_RUNTIME,
        "RUNTIME_ERROR",
        "Inspect stderr/logs or retry with `--dry-run` to validate resolved inputs.",
        False,
        {},
    )


def format_error_envelope(exc: BaseException) -> dict[str, Any]:
    """Build a uniform machine-first JSON error envelope for CLI `--json` and MCP responses."""
    exit_code, code, hint, retryable, details = classify_error(exc)
    return {
        "ok": False,
        "error_type": type(exc).__name__,
        "code": code,
        "exit_code": exit_code,
        "message": str(exc),
        "hint": hint,
        "retryable": retryable,
        "details": details,
    }
