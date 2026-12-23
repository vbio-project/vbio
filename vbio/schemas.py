"""Self-describing multi-format tool schemas (MCP, Gemini, OpenAI, JSON) for vBio."""
from __future__ import annotations

from typing import Any

from vbio.registry import ArmRegistry, get_registry
from vbio.types import VALID_MODES

_SUPPORTED_FORMATS = ("mcp", "gemini", "openai", "json")


def collect_engine_schemas(
    *,
    arm: str | None = None,
    registry: ArmRegistry | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate optional per-engine parameter JSON Schemas from installed `vbio.arms` plugins."""
    reg = registry or get_registry()
    if arm is not None:
        selected = {arm.strip().lower(): reg.get(arm)}
    else:
        selected = reg.all_arms()

    out: dict[str, dict[str, Any]] = {}
    for arm_name, plugin in sorted(selected.items()):
        fn = getattr(plugin, "engine_schemas", None)
        if not callable(fn):
            continue
        raw_map = fn()
        if not isinstance(raw_map, dict):
            continue
        for eng_name, schema in raw_map.items():
            if not isinstance(schema, dict):
                continue
            entry = dict(schema)
            entry.setdefault("arm", arm_name)
            key = eng_name if eng_name not in out else f"{arm_name}:{eng_name}"
            out[key] = entry
    return out


def build_tool_definitions(
    *,
    include_serve: bool = False,
    read_only: bool = False,
    registry: ArmRegistry | None = None,
) -> list[dict[str, Any]]:
    """Build canonical MCP-compatible tool definitions enriched with live discovered arms/engines."""
    reg = registry or get_registry()
    arms = sorted(reg.all_arms().keys())
    arm_hint = f" Installed arms: {', '.join(arms)}." if arms else " No arms currently installed."

    tools: list[dict[str, Any]] = [
        {
            "name": "vbio_info",
            "description": (
                "Inspect host hardware (NVIDIA CUDA, AMD ROCm, Apple Silicon Metal), Python runtime, "
                f"installed vBio arms, and engine readiness summary.{arm_hint}"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        },
        {
            "name": "vbio_list_arms",
            "description": "List installed `vbio.arms` plugins, load warnings, and install hints for official ecosystem arms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_uninstalled": {
                        "type": "boolean",
                        "description": "Include uninstalled official ecosystem arms with pip install hints (default true).",
                        "default": True,
                    }
                },
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        },
        {
            "name": "vbio_list_engines",
            "description": (
                "List registered biomolecular inference, folding, inverse-folding, embedding, and design engines "
                "across installed vBio arms, including binary/weight readiness and supported execution modes."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "description": "Optional arm filter (e.g. 'vprot', 'vdna')."},
                    "modality": {
                        "type": "string",
                        "description": "Optional modality filter (e.g. 'antibody', 'protein', 'dna', 'structure-prediction').",
                    },
                    "weights_dir": {"type": "string", "description": "Optional weights root directory to probe."},
                },
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        },
        {
            "name": "vbio_weights_status",
            "description": (
                "Inspect on-disk model weight readiness, upstream license terms, license URLs, "
                "and whether explicit `--accept-license` approval is required."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "arm": {"type": "string", "description": "Optional arm filter."},
                    "engine": {
                        "type": "string",
                        "description": "Engine ID to filter by, or 'all' (default).",
                        "default": "all",
                    },
                    "weights_dir": {"type": "string", "description": "Optional root weights directory."},
                    "include_optional": {
                        "type": "boolean",
                        "description": "Include optional weight artifacts (default true).",
                        "default": True,
                    },
                },
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        },
        {
            "name": "vbio_inspect_structure",
            "description": (
                "Context-window-safe inspection of a `.pdb`, `.cif`/`.mmcif`, or `.qv` Quiver structure file. "
                "Returns chain IDs, residue/atom counts, and top Quiver scores without dumping raw atomic coordinates."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to a .pdb, .cif, .mmcif, or .qv file."},
                    "max_chains": {
                        "type": "integer",
                        "description": "Maximum chain summaries to return (default 64).",
                        "default": 64,
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "Maximum Quiver entries to preview (default 20).",
                        "default": 20,
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            "annotations": {
                "readOnlyHint": True,
                "destructiveHint": False,
                "idempotentHint": True,
                "openWorldHint": False,
            },
        },
    ]

    if not read_only:
        tools.extend(
            [
                {
                    "name": "vbio_setup_weights",
                    "description": (
                        "Opt-in download and/or pack model weights from official upstream hosts. "
                        "Always preflight with `dry_run=true` first. Restricted/non-commercial/custom-terms "
                        "weights fail with LICENSE_REQUIRED unless `accept_license=true` (only set after explicit user approval)."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "arm": {"type": "string", "description": "Optional arm selector."},
                            "engine": {"type": "string", "description": "Engine ID or 'all'.", "default": "all"},
                            "artifacts": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Specific weight artifact IDs to install.",
                            },
                            "weights_dir": {"type": "string", "description": "Destination weights root directory."},
                            "include_optional": {"type": "boolean", "default": False},
                            "download_only": {"type": "boolean", "default": False},
                            "pack_only": {"type": "boolean", "default": False},
                            "force": {"type": "boolean", "default": False},
                            "dry_run": {
                                "type": "boolean",
                                "description": "Preview planned downloads and license gates without writing files (default true recommended for preflight).",
                                "default": False,
                            },
                            "accept_license": {
                                "type": "boolean",
                                "description": "Explicitly accept restricted upstream license terms (ONLY set true after explicit user confirmation).",
                                "default": False,
                            },
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": False,
                        "idempotentHint": True,
                        "openWorldHint": True,
                    },
                },
                {
                    "name": "vbio_run",
                    "description": (
                        "Run any registered vBio engine under the 3-mode execution contract: "
                        "`fast` (native Tensor Core/MPS/MFMA), `exact` (strict IEEE FP32 parity), "
                        "or `upstream` (official upstream reference passthrough). "
                        "Use `dry_run=true` to validate inputs and inspect resolved commands before GPU execution."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "engine": {"type": "string", "description": "Canonical engine ID or alias (e.g. 'vprot-rfantibody', 'vprot-mpnn')."},
                            "out_dir": {"type": "string", "description": "Output directory for artifacts and vbio_run.json."},
                            "mode": {
                                "type": "string",
                                "enum": list(VALID_MODES),
                                "description": "Execution mode: 'fast' (default), 'exact', or 'upstream'.",
                                "default": "fast",
                            },
                            "arm": {"type": "string", "description": "Optional arm selector (auto-detected from engine)."},
                            "weights_dir": {"type": "string", "description": "Optional weights root directory."},
                            "dry_run": {
                                "type": "boolean",
                                "description": "Validate parameters and return planned command without running GPU work.",
                                "default": False,
                            },
                            "accept_license": {
                                "type": "boolean",
                                "description": "Accept restricted upstream terms for `--upstream` mode (ONLY after user approval).",
                                "default": False,
                            },
                            "params": {
                                "type": "object",
                                "description": "Engine-specific keyword parameters (see `vbio schema` or `vbio://schemas` for per-engine fields).",
                            },
                        },
                        "required": ["engine", "out_dir"],
                        "additionalProperties": False,
                    },
                    "annotations": {
                        "readOnlyHint": False,
                        "destructiveHint": False,
                        "idempotentHint": False,
                        "openWorldHint": True,
                    },
                },
            ]
        )

    if include_serve:
        tools.extend(
            [
                {
                    "name": "vbio_serve_health",
                    "description": "Query `/health` on a connected resident `vbio serve` daemon (VRAM, loaded models, batcher stats).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "arm": {"type": "string", "description": "Optional arm key when multiple servers are configured."}
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
                },
                {
                    "name": "vbio_serve_models",
                    "description": "List available and currently VRAM-resident models on a connected `vbio serve` daemon.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "arm": {"type": "string", "description": "Optional arm key."}
                        },
                        "additionalProperties": False,
                    },
                    "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
                },
            ]
        )
        if not read_only:
            tools.extend(
                [
                    {
                        "name": "vbio_fold",
                        "description": "Predict 3D biomolecular structure via a connected resident `vbio serve` daemon (`POST /v1/fold`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model": {"type": "string", "default": "vprot-boltz2"},
                                "sequences": {
                                    "type": "array",
                                    "items": {"type": "object"},
                                    "description": "Chain specifications (e.g. `[{\"id\": \"A\", \"kind\": \"protein\", \"sequence\": \"...\"}]`).",
                                },
                                "pdb_path": {"type": "string", "description": "Optional input PDB path (e.g. for vprot-rf2 / vprot-af2ig)."},
                                "out_path": {"type": "string", "description": "Optional output structure path."},
                                "recycles": {"type": "integer"},
                                "samples": {"type": "integer"},
                                "seed": {"type": "integer", "default": 42},
                                "arm": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                    },
                    {
                        "name": "vbio_inverse_fold",
                        "description": "Design or score amino-acid sequences for a 3D backbone via resident `vbio serve` (`POST /v1/inverse-fold`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model": {"type": "string", "default": "vprot-mpnn"},
                                "pdb_path": {"type": "string", "description": "Input backbone PDB path."},
                                "pdb": {"type": "string", "description": "Optional inline PDB text."},
                                "num_seqs": {"type": "integer", "default": 4},
                                "temp": {"type": "number"},
                                "seed": {"type": "integer", "default": 42},
                                "arm": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                    },
                    {
                        "name": "vbio_embed",
                        "description": "Extract protein/sequence language model embeddings, log-likelihood scores, or generations (`POST /v1/embed`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "model": {"type": "string", "default": "vprot-esmc"},
                                "sequence": {"type": "string"},
                                "sequences": {"type": "array", "items": {"type": "string"}},
                                "op": {"type": "string", "enum": ["embed", "score", "generate"], "default": "embed"},
                                "arm": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
                    },
                    {
                        "name": "vbio_relax",
                        "description": "Run native GPU Amber99SB relaxation and optional PyRosetta-free interface scoring (`POST /v1/relax`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "pdb_path": {"type": "string"},
                                "out_path": {"type": "string"},
                                "n_relax": {"type": "integer", "default": 1},
                                "score": {"type": "boolean", "default": False},
                                "amber_de": {"type": "boolean", "default": False},
                                "arm": {"type": "string"},
                            },
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                    },
                    {
                        "name": "vbio_generate",
                        "description": "Autoregressive sequence generation (e.g. DNA/genomic Evo 2 via `vdna serve`, `POST /v1/generate`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "prompt": {"type": "string"},
                                "model": {"type": "string"},
                                "max_tokens": {"type": "integer"},
                                "temperature": {"type": "number"},
                                "arm": {"type": "string"},
                            },
                            "required": ["prompt"],
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
                    },
                    {
                        "name": "vbio_score",
                        "description": "Compute sequence log-likelihood / perplexity scores via resident `vbio serve` (`POST /v1/score`).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "sequence": {"type": "string"},
                                "model": {"type": "string"},
                                "arm": {"type": "string"},
                            },
                            "required": ["sequence"],
                            "additionalProperties": False,
                        },
                        "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
                    },
                ]
            )

    return tools


def _sanitize_gemini_schema(node: Any) -> Any:
    """Strip JSON Schema keys not accepted by Gemini FunctionDeclaration parameters."""
    if isinstance(node, list):
        return [_sanitize_gemini_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    skip = {"$schema", "additionalProperties", "default"}
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in skip:
            continue
        out[k] = _sanitize_gemini_schema(v)
    return out


def export_tool_schemas(
    *,
    fmt: str = "mcp",
    arm: str | None = None,
    include_serve: bool = False,
    read_only: bool = False,
    registry: ArmRegistry | None = None,
) -> Any:
    """Export vBio tool definitions in `mcp`, `gemini`, `openai`, or full `json` catalog format."""
    key = fmt.strip().lower()
    if key not in _SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported schema format {fmt!r}. Expected one of: {', '.join(_SUPPORTED_FORMATS)}")

    reg = registry or get_registry()
    tools = build_tool_definitions(include_serve=include_serve, read_only=read_only, registry=reg)

    if key == "mcp":
        return tools

    if key == "gemini":
        return [
            {
                "name": t["name"],
                "description": t["description"],
                "parameters": _sanitize_gemini_schema(t["inputSchema"]),
            }
            for t in tools
        ]

    if key == "openai":
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in tools
        ]

    # fmt == "json": full self-describing manifest
    from vbio import __version__

    return {
        "vbio_version": __version__,
        "arms": reg.list_arms(include_uninstalled=True),
        "tools": tools,
        "engine_schemas": collect_engine_schemas(arm=arm, registry=reg),
        "resources": [
            {"uri": "vbio://info", "name": "Host & Arm Info", "mimeType": "application/json"},
            {"uri": "vbio://arms", "name": "vBio Arms Catalog", "mimeType": "application/json"},
            {"uri": "vbio://engines", "name": "vBio Engines Catalog", "mimeType": "application/json"},
            {"uri": "vbio://weights", "name": "vBio Weights & Licenses", "mimeType": "application/json"},
            {"uri": "vbio://schemas", "name": "vBio Engine Parameter Schemas", "mimeType": "application/json"},
            {"uri": "vbio://skill", "name": "vBio Agent Playbook (SKILL.md)", "mimeType": "text/markdown"},
        ],
    }
