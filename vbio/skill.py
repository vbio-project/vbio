"""Bundled agent playbook (`SKILL.md`) and MCP host configuration helper."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


def get_skill_path() -> Path:
    """Return the path to the bundled `SKILL.md` playbook."""
    return Path(__file__).resolve().parent / "SKILL.md"


def get_skill_text() -> str:
    """Return the bundled `SKILL.md` agent operating playbook as UTF-8 text."""
    return get_skill_path().read_text(encoding="utf-8")


def build_mcp_client_config(
    *,
    command: str = "vbio",
    server_url: str | None = None,
    arm_urls: dict[str, str] | None = None,
    read_only: bool = False,
    allow_read_roots: Sequence[str | Path] = (),
    allow_write_roots: Sequence[str | Path] = (),
) -> dict[str, Any]:
    """Generate a ready-to-paste `mcpServers` JSON snippet for MCP-compatible hosts."""
    args: list[str] = ["mcp"]
    if read_only:
        args.append("--read-only")
    if server_url:
        args.extend(["--server-url", server_url])
    for arm, url in sorted((arm_urls or {}).items()):
        args.extend(["--arm-url", f"{arm}={url}"])
    for root in allow_read_roots:
        args.extend(["--allow-read-root", str(root)])
    for root in allow_write_roots:
        args.extend(["--allow-write-root", str(root)])
    return {
        "mcpServers": {
            "vbio": {
                "command": command,
                "args": args,
            }
        }
    }
