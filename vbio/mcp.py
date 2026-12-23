"""Zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 stdio server for vBio."""
from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from vbio import __version__
from vbio.artifacts import inspect_structure_file, summarize_run_result
from vbio.client import VBioClient
from vbio.errors import format_error_envelope
from vbio.hub import list_arms, list_engines, run as hub_run, setup_weights, weights_status
from vbio.registry import ArmRegistry, get_registry
from vbio.runtime import system_info
from vbio.schemas import build_tool_definitions, collect_engine_schemas
from vbio.skill import get_skill_text

MCP_PROTOCOL_VERSION = "2024-11-05"

_SERVE_TOOLS: frozenset[str] = frozenset(
    {
        "vbio_serve_health",
        "vbio_serve_models",
        "vbio_fold",
        "vbio_inverse_fold",
        "vbio_embed",
        "vbio_relax",
        "vbio_generate",
        "vbio_score",
    }
)

_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "vbio_setup_weights",
        "vbio_run",
        "vbio_fold",
        "vbio_inverse_fold",
        "vbio_relax",
        "vbio_generate",
    }
)


@dataclass
class MCPConfig:
    """Configuration and safety guardrails for `vbio mcp`."""

    read_only: bool = False
    allow_read_roots: list[Path] = field(default_factory=list)
    allow_write_roots: list[Path] = field(default_factory=list)
    max_candidates: int = 20
    server_url: str | None = None
    arm_urls: dict[str, str] = field(default_factory=dict)
    api_key: str | None = None
    weights_dir: Path | None = None


class VBioMCPServer:
    """Pure-stdlib MCP server exposing vBio discovery, execution, and serving tools."""

    def __init__(
        self,
        config: MCPConfig | None = None,
        *,
        registry: ArmRegistry | None = None,
    ) -> None:
        self.config = config or MCPConfig()
        self.registry = registry or get_registry()
        self._has_serve = bool(self.config.server_url or self.config.arm_urls)
        self._client: VBioClient | None = None
        if self._has_serve:
            self._client = VBioClient(
                base_url=self.config.server_url,
                arms=self.config.arm_urls or None,
                api_key=self.config.api_key,
            )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    def _validate_read_path(self, target: Path, *, label: str) -> Path:
        if not self.config.allow_read_roots:
            return target
        resolved = target.resolve()
        for root in self.config.allow_read_roots:
            r_res = root.resolve()
            if resolved == r_res or r_res in resolved.parents:
                return target
        allowed = ", ".join(str(r) for r in self.config.allow_read_roots)
        raise PermissionError(
            f"{label} '{target}' is outside permitted --allow-read-root directories ({allowed})."
        )

    def _validate_write_path(self, target: Path, *, label: str) -> Path:
        if not self.config.allow_write_roots:
            return target
        resolved = target.resolve()
        for root in self.config.allow_write_roots:
            r_res = root.resolve()
            if resolved == r_res or r_res in resolved.parents:
                return target
        allowed = ", ".join(str(r) for r in self.config.allow_write_roots)
        raise PermissionError(
            f"{label} '{target}' is outside permitted --allow-write-root directories ({allowed})."
        )

    def _info_payload(self) -> dict[str, Any]:
        arms = list_arms(include_uninstalled=True, registry=self.registry)
        installed = self.registry.all_arms()
        arm_details: dict[str, Any] = {}
        total_engines = 0
        ready_engines = 0
        for arm_name, plugin in sorted(installed.items()):
            engs = plugin.list_engines(weights_dir=self.config.weights_dir)
            n_total = len(engs)
            n_ready = sum(1 for e in engs.values() if e.get("ready"))
            total_engines += n_total
            ready_engines += n_ready
            arm_details[arm_name] = {
                "version": str(getattr(plugin, "version", "0.0.0")),
                "engines_ready": n_ready,
                "engines_total": n_total,
                "modalities": list(getattr(plugin, "modalities", ())),
            }
        return {
            "ok": True,
            "vbio_version": __version__,
            "system": system_info(),
            "arms": arms,
            "arm_details": arm_details,
            "engines_summary": {"ready": ready_engines, "total": total_engines},
            "mcp": {
                "read_only": self.config.read_only,
                "serve_connected": self._has_serve,
                "max_candidates": self.config.max_candidates,
            },
        }

    def _resources_list(self) -> list[dict[str, Any]]:
        return [
            {
                "uri": "vbio://info",
                "name": "vBio System & Arm Info",
                "description": "Host GPUs (CUDA/ROCm/Metal), installed vBio arms, and readiness summary.",
                "mimeType": "application/json",
            },
            {
                "uri": "vbio://arms",
                "name": "vBio Arms Catalog",
                "description": "Installed vbio.arms plugins and ecosystem install hints.",
                "mimeType": "application/json",
            },
            {
                "uri": "vbio://engines",
                "name": "vBio Engines Catalog",
                "description": "All registered engines across installed arms with modes and readiness.",
                "mimeType": "application/json",
            },
            {
                "uri": "vbio://weights",
                "name": "vBio Weights & Upstream Licenses",
                "description": "On-disk weight readiness and upstream license classifications.",
                "mimeType": "application/json",
            },
            {
                "uri": "vbio://schemas",
                "name": "vBio Engine Parameter Schemas",
                "description": "Per-engine JSON Schema parameter specifications exposed by installed arms.",
                "mimeType": "application/json",
            },
            {
                "uri": "vbio://skill",
                "name": "vBio Agent Playbook (SKILL.md)",
                "description": "Recommended operating protocol for AIxBio agents using vBio.",
                "mimeType": "text/markdown",
            },
        ]

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "vbio://info":
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(self._info_payload(), indent=2)}
        if uri == "vbio://arms":
            data = list_arms(include_uninstalled=True, registry=self.registry)
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
        if uri == "vbio://engines":
            data = list_engines(weights_dir=self.config.weights_dir, registry=self.registry)
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
        if uri == "vbio://weights":
            data = weights_status(weights_dir=self.config.weights_dir, registry=self.registry)
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
        if uri == "vbio://schemas":
            data = collect_engine_schemas(registry=self.registry)
            return {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
        if uri == "vbio://skill":
            return {"uri": uri, "mimeType": "text/markdown", "text": get_skill_text()}
        raise ValueError(f"Unknown vBio resource URI: {uri!r}")

    def _prompts_list(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "vbio-design-workflow",
                "description": "Guided preflight -> dry-run -> native --fast biomolecular design workflow.",
                "arguments": [
                    {"name": "engine", "description": "Target vBio engine ID (e.g. vprot-rfantibody)", "required": True},
                    {"name": "goal", "description": "Design objective (e.g. target antigen / sequence goal)", "required": False},
                ],
            },
            {
                "name": "vbio-verify-parity",
                "description": "Compare --fast, --exact (IEEE FP32), and --upstream reference execution for scientific verification.",
                "arguments": [
                    {"name": "engine", "description": "Target vBio engine ID", "required": True},
                ],
            },
        ]

    def _get_prompt(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "vbio-design-workflow":
            engine = str(arguments.get("engine") or "<engine>")
            goal = str(arguments.get("goal") or "biomolecular design")
            text = (
                f"Run a safe vBio workflow for `{engine}` ({goal}):\n"
                "1. Inspect `vbio://info`, `vbio://engines`, and `vbio_weights_status`.\n"
                "2. If weights are missing and require `--accept-license`, present the upstream license URL to the user and wait for confirmation.\n"
                "3. Call `vbio_run` with `dry_run=true` first to validate parameters.\n"
                "4. Execute `vbio_run` with `mode='fast'`, then inspect outputs via `vbio_inspect_structure`."
            )
            return {
                "description": "Safe vBio biomolecular design workflow",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        if name == "vbio-verify-parity":
            engine = str(arguments.get("engine") or "<engine>")
            text = (
                f"Verify numerical parity for `{engine}` under the vBio 3-mode contract:\n"
                "1. Run `vbio_run` with `mode='exact'` (strict IEEE FP32) and `mode='fast'` (native Tensor Core/MPS/MFMA).\n"
                "2. Optionally run `mode='upstream'` if the official upstream reference tool is installed (respecting upstream license gates).\n"
                "3. Report max score/coordinate delta and artifact paths."
            )
            return {
                "description": "3-mode parity verification workflow",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            }
        raise ValueError(f"Unknown vBio prompt: {name!r}")

    def _dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.config.read_only and name in _MUTATING_TOOLS:
            raise PermissionError(
                f"Tool {name!r} is disabled because `vbio mcp` is running in --read-only mode."
            )

        if name == "vbio_info":
            return self._info_payload()

        if name == "vbio_list_arms":
            include_uninstalled = bool(arguments.get("include_uninstalled", True))
            return {"ok": True, "arms": list_arms(include_uninstalled=include_uninstalled, registry=self.registry)}

        if name == "vbio_list_engines":
            wdir = arguments.get("weights_dir") or self.config.weights_dir
            engines = list_engines(
                arm=arguments.get("arm"),
                modality=arguments.get("modality"),
                weights_dir=wdir,
                registry=self.registry,
            )
            return {"ok": True, "count": len(engines), "engines": engines}

        if name == "vbio_weights_status":
            wdir = arguments.get("weights_dir") or self.config.weights_dir
            rows = weights_status(
                arm=arguments.get("arm"),
                engine=str(arguments.get("engine", "all")),
                weights_dir=wdir,
                include_optional=bool(arguments.get("include_optional", True)),
                registry=self.registry,
            )
            return {"ok": True, "count": len(rows), "weights": rows}

        if name == "vbio_inspect_structure":
            path = arguments.get("path")
            if not path:
                raise ValueError("`path` is required for vbio_inspect_structure.")
            self._validate_read_path(Path(path), label="path")
            summary = inspect_structure_file(
                path,
                max_chains=int(arguments.get("max_chains", 64)),
                max_entries=int(arguments.get("max_entries", self.config.max_candidates)),
            )
            return {"ok": True, **summary}

        if name == "vbio_setup_weights":
            wdir_arg = arguments.get("weights_dir") or self.config.weights_dir
            dry_run = bool(arguments.get("dry_run", False))
            if wdir_arg is not None and not dry_run:
                self._validate_write_path(Path(wdir_arg), label="weights_dir")
            actions = setup_weights(
                arm=arguments.get("arm"),
                engine=str(arguments.get("engine", "all")),
                artifacts=arguments.get("artifacts"),
                weights_dir=wdir_arg,
                include_optional=bool(arguments.get("include_optional", False)),
                download_only=bool(arguments.get("download_only", False)),
                pack_only=bool(arguments.get("pack_only", False)),
                force=bool(arguments.get("force", False)),
                dry_run=dry_run,
                accept_license=bool(arguments.get("accept_license", False)),
                registry=self.registry,
            )
            return {"ok": True, "actions": actions}

        if name == "vbio_run":
            engine = arguments.get("engine")
            out_dir = arguments.get("out_dir")
            if not engine or not out_dir:
                raise ValueError("`engine` and `out_dir` are required for vbio_run.")
            dry_run = bool(arguments.get("dry_run", False))
            out_path = Path(out_dir)
            if not dry_run:
                self._validate_write_path(out_path, label="out_dir")
            params = dict(arguments.get("params") or {})
            wdir = arguments.get("weights_dir") or self.config.weights_dir
            res = hub_run(
                str(engine),
                out_dir=out_path,
                mode=str(arguments.get("mode", "fast")),
                arm=arguments.get("arm"),
                weights_dir=wdir,
                dry_run=dry_run,
                accept_license=bool(arguments.get("accept_license", False)),
                registry=self.registry,
                **params,
            )
            return {"ok": True, **summarize_run_result(res, max_candidates=self.config.max_candidates)}

        if name in _SERVE_TOOLS:
            if self._client is None:
                raise RuntimeError(
                    f"Tool {name!r} requires a connected `vbio serve` daemon "
                    "(start `vbio mcp` with `--server-url http://127.0.0.1:8000` or `--arm-url vprot=...`)."
                )
            arm = arguments.get("arm")
            if name == "vbio_serve_health":
                return {"ok": True, "health": self._client.health(arm=arm)}
            if name == "vbio_serve_models":
                return {"ok": True, "models": self._client.models(arm=arm)}
            if name == "vbio_fold":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                if kw.get("pdb_path"):
                    self._validate_read_path(Path(kw["pdb_path"]), label="pdb_path")
                if kw.get("out_path"):
                    self._validate_write_path(Path(kw["out_path"]), label="out_path")
                return {"ok": True, "result": self._client.fold(arm=arm, **kw)}
            if name == "vbio_inverse_fold":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                if kw.get("pdb_path"):
                    self._validate_read_path(Path(kw["pdb_path"]), label="pdb_path")
                return {"ok": True, "result": self._client.inverse_fold(arm=arm, **kw)}
            if name == "vbio_embed":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                return {"ok": True, "result": self._client.embed(arm=arm, **kw)}
            if name == "vbio_relax":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                if kw.get("pdb_path"):
                    self._validate_read_path(Path(kw["pdb_path"]), label="pdb_path")
                if kw.get("out_path"):
                    self._validate_write_path(Path(kw["out_path"]), label="out_path")
                return {"ok": True, "result": self._client.relax(arm=arm, **kw)}
            if name == "vbio_generate":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                return {"ok": True, "result": self._client.generate(arm=arm, **kw)}
            if name == "vbio_score":
                kw = {k: v for k, v in arguments.items() if k != "arm" and v is not None}
                return {"ok": True, "result": self._client.score(arm=arm, **kw)}

        raise ValueError(f"Unknown MCP tool: {name!r}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        is_notification = "id" not in msg

        if not isinstance(method, str):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid Request: missing string 'method'."},
            }

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {
                        "name": "vbio",
                        "version": __version__,
                    },
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {
                    "tools": build_tool_definitions(
                        include_serve=self._has_serve,
                        read_only=self.config.read_only,
                        registry=self.registry,
                    )
                }
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_args, dict):
                    raise ValueError("MCP `tools/call` arguments must be a JSON object.")
                try:
                    # Redirect any accidental stdout prints from arm plugins to stderr so stdio JSON-RPC stays clean
                    with contextlib.redirect_stdout(sys.stderr):
                        payload = self._dispatch_tool(tool_name, tool_args)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    }
                except Exception as exc:
                    envelope = format_error_envelope(exc)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(envelope, indent=2)}],
                        "structuredContent": envelope,
                        "isError": True,
                    }
            elif method == "resources/list":
                result = {"resources": self._resources_list()}
            elif method == "resources/read":
                uri = str(params.get("uri", ""))
                result = {"contents": [self._read_resource(uri)]}
            elif method == "prompts/list":
                result = {"prompts": self._prompts_list()}
            elif method == "prompts/get":
                pname = str(params.get("name", ""))
                pargs = params.get("arguments") or {}
                result = self._get_prompt(pname, pargs)
            else:
                if is_notification:
                    return None
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
        except Exception as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _write_frame(out_stream: TextIO, payload: dict[str, Any], *, content_length_framed: bool) -> None:
        encoded = json.dumps(payload)
        if content_length_framed:
            nbytes = len(encoded.encode("utf-8"))
            out_stream.write(f"Content-Length: {nbytes}\r\n\r\n{encoded}")
        else:
            out_stream.write(encoded + "\n")
        out_stream.flush()

    def serve_stdio(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> int:
        """Run the JSON-RPC 2.0 MCP loop over stdio.

        Supports both newline-delimited JSON-RPC (standard MCP stdio transport)
        and LSP-style `Content-Length: N\\r\\n\\r\\n` framing automatically.
        """
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout

        try:
            while True:
                raw_line = in_stream.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue

                content_length_framed = False
                if line.lower().startswith("content-length:"):
                    content_length_framed = True
                    try:
                        length = int(line.split(":", 1)[1].strip())
                    except ValueError as exc:
                        self._write_frame(
                            out_stream,
                            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid Content-Length: {exc}"}},
                            content_length_framed=True,
                        )
                        continue
                    # Consume any remaining header lines until blank separator line
                    while True:
                        hdr = in_stream.readline()
                        if not hdr or hdr.strip() == "":
                            break
                    payload_text = in_stream.read(length)
                else:
                    payload_text = line

                try:
                    msg = json.loads(payload_text)
                except json.JSONDecodeError as exc:
                    self._write_frame(
                        out_stream,
                        {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                        content_length_framed=content_length_framed,
                    )
                    continue

                if not isinstance(msg, dict):
                    self._write_frame(
                        out_stream,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request: JSON-RPC message must be an object."},
                        },
                        content_length_framed=content_length_framed,
                    )
                    continue

                resp = self.handle_message(msg)
                if resp is not None:
                    self._write_frame(out_stream, resp, content_length_framed=content_length_framed)
        finally:
            self.close()
        return 0
