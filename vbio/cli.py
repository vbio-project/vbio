"""Unified command-line interface (`vbio`) for the vBio biomolecular inference & design Hub."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vbio import __version__
from vbio.errors import EXIT_USAGE, format_error_envelope
from vbio.hub import (
    format_command,
    list_arms,
    list_engines,
    load_job_config,
    run as hub_run,
    setup_weights,
    weights_status,
)
from vbio.mcp import MCPConfig, VBioMCPServer
from vbio.registry import get_registry
from vbio.runtime import detect_gpus, system_info
from vbio.schemas import export_tool_schemas
from vbio.skill import build_mcp_client_config, get_skill_text
from vbio.types import (
    ArmNotFoundError,
    EngineNotFoundError,
    LicenseAcceptanceRequiredError,
    UpstreamNotAvailableError,
)


def _emit_error(exc: BaseException, *, as_json: bool = False) -> int:
    envelope = format_error_envelope(exc)
    if as_json:
        print(json.dumps(envelope, indent=2))
    else:
        print(f"Error: {exc}", file=sys.stderr)
    return int(envelope["exit_code"])


def _coerce_scalar(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _parse_generic_run_args(tokens: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Fallback flag parser for arms that do not supply a custom `parse_run_args` hook."""
    kwargs: dict[str, Any] = {}
    positional: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            body = tok[2:]
            if "=" in body:
                raw_k, raw_v = body.split("=", 1)
                key = raw_k.replace("-", "_")
                kwargs[key] = _coerce_scalar(raw_v)
                i += 1
            elif i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                key = body.replace("-", "_")
                vals: list[str] = []
                j = i + 1
                while j < len(tokens) and not tokens[j].startswith("-"):
                    vals.append(tokens[j])
                    j += 1
                kwargs[key] = _coerce_scalar(vals[0]) if len(vals) == 1 else [_coerce_scalar(v) for v in vals]
                i = j
            else:
                key = body.replace("-", "_")
                kwargs[key] = True
                i += 1
        else:
            positional.append(tok)
            i += 1
    return kwargs, positional


def _run_info_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio info",
        description="Print host hardware (CUDA/ROCm/Metal), installed vBio arms, and engine readiness.",
    )
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    reg = get_registry()
    sys_info = system_info()
    arms = list_arms(include_uninstalled=True, registry=reg)
    installed_arms = reg.all_arms()

    arm_details: dict[str, Any] = {}
    total_engines = 0
    ready_engines = 0
    for arm_name, plugin in sorted(installed_arms.items()):
        engs = plugin.list_engines()
        n_total = len(engs)
        n_ready = sum(1 for e in engs.values() if e.get("ready"))
        total_engines += n_total
        ready_engines += n_ready
        detail: dict[str, Any] = {
            "version": str(getattr(plugin, "version", "0.0.0")),
            "engines_total": n_total,
            "engines_ready": n_ready,
            "modalities": list(getattr(plugin, "modalities", ())),
        }
        info_fn = getattr(plugin, "info", None)
        if callable(info_fn):
            try:
                detail["diagnostics"] = info_fn()
            except Exception as exc:
                detail["diagnostics_error"] = str(exc)
        arm_details[arm_name] = detail

    payload = {
        "vbio_version": __version__,
        "system": sys_info,
        "arms": arms,
        "arm_details": arm_details,
        "load_errors": reg.load_errors(),
        "engines_summary": {"ready": ready_engines, "total": total_engines},
    }
    if args.as_json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"vBio {__version__} (Universal Biomolecular Inference & Design Hub)")
    print(f"  Python: {sys_info['python']} ({sys_info['machine']})")
    gpus = detect_gpus()
    if gpus:
        for idx, g in enumerate(gpus):
            print(f"  GPU {idx}: {g.name} [{g.backend}/{g.arch}, {g.memory_mib} MiB, driver {g.driver_version}]")
    else:
        print("  GPUs: none detected (CPU host)")

    if installed_arms:
        print("  Installed arms:")
        for arm_name, det in arm_details.items():
            mods = ", ".join(det["modalities"])
            print(
                f"    - {arm_name} v{det['version']} | engines: {det['engines_ready']}/{det['engines_total']} ready"
                + (f" | modalities: {mods}" if mods else "")
            )
    else:
        print('  Installed arms: none (install e.g. `pip install "vbio-core[prot]"` or `pip install "vbio-core[dna]"`)')

    if reg.load_errors():
        print("  Arm load warnings:")
        for ep_name, err in sorted(reg.load_errors().items()):
            print(f"    ! {ep_name}: {err}")
    return 0


def _run_arms_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio arms",
        description="List installed `vbio.arms` plugins and available ecosystem arms.",
    )
    ap.add_argument("--installed-only", action="store_true", help="Only show installed arms")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    arms = list_arms(include_uninstalled=not args.installed_only)
    if args.as_json:
        print(json.dumps(arms, indent=2))
        return 0

    print(f"vBio {__version__} — Arms (`vbio.arms` entry points):")
    if not arms:
        print('  (no arms installed; run `pip install "vbio-core[prot]"` or `pip install "vbio-core[dna]"`)')
        return 0
    for name, info in arms.items():
        if info.get("installed"):
            mods = ", ".join(info.get("modalities", ()))
            ver = info.get("version", "")
            print(f"  - {name} v{ver} [INSTALLED] | modalities: {mods}")
            if info.get("description"):
                print(f"      {info['description']}")
        elif info.get("error"):
            print(f"  - {name} [LOAD ERROR] | {info['error']}")
        else:
            hint = info.get("install_hint", "")
            print(f"  - {name} [NOT INSTALLED] | {hint}")
            if info.get("description"):
                print(f"      {info['description']}")
    return 0


def _run_engines_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio engines",
        description="List registered engines across installed vBio arms.",
    )
    ap.add_argument("--arm", type=str, default=None, help="Filter by arm (e.g. vprot, vdna)")
    ap.add_argument("--modality", "-m", type=str, default=None, help="Filter by modality (e.g. antibody, dna, fold)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory to probe")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")
    args = ap.parse_args(argv)

    try:
        engines = list_engines(arm=args.arm, modality=args.modality, weights_dir=args.weights_dir)
    except (ArmNotFoundError, ValueError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    if args.as_json:
        print(json.dumps(engines, indent=2))
        return 0

    print(f"vBio {__version__} — Registered Engines ({len(engines)}):")
    if not engines:
        print('  (no matching engines; install an arm such as `pip install "vbio-core[prot]"`)')
        return 0
    for name, info in engines.items():
        status = "READY" if info.get("ready") else "NOT READY"
        modes = ", ".join(info.get("modes", ()))
        mods = ", ".join(info.get("modalities", ()))
        arm_tag = info.get("arm", "?")
        print(f"  - {name} [{arm_tag}] [{status}] | modes: {modes} | modalities: {mods}")
        if info.get("description"):
            print(f"      {info['description']}")
    return 0


def _run_weights_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio weights",
        description="Inspect and opt-in install model weights across vBio arms with explicit upstream license gating.",
    )
    sub = ap.add_subparsers(dest="subcmd")

    p_stat = sub.add_parser("status", help="List model weights, readiness, and upstream licenses")
    p_stat.add_argument("--arm", type=str, default=None, help="Filter by arm (e.g. vprot, vdna)")
    p_stat.add_argument("--engine", "-e", type=str, default="all", help="Filter by engine ID or 'all'")
    p_stat.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory")
    p_stat.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    for name, help_text in (
        ("setup", "Opt-in download and pack model weights with upstream license gating"),
        ("install", "Alias for `vbio weights setup`"),
        ("pack", "Pack already-downloaded raw checkpoints offline without network access"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--arm", type=str, default=None, help="Target arm (optional when --engine or --artifact is set)")
        p.add_argument("--engine", "-e", type=str, default="all", help="Engine ID (default: all)")
        p.add_argument("--artifact", "-a", nargs="+", default=None, help="Specific weight artifact IDs")
        p.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory")
        p.add_argument("--include-optional", action="store_true", help="Include optional model checkpoints")
        if name in ("setup", "install"):
            p.add_argument("--download-only", action="store_true", help="Only download raw checkpoints without packing")
            p.add_argument("--remove-raw", action="store_true", help="Delete downloaded raw checkpoints after packing")
            p.add_argument(
                "--accept-license",
                action="store_true",
                help="Explicitly accept upstream non-commercial, source-available, or custom model license terms",
            )
        p.add_argument("--force", action="store_true", help="Re-download/re-pack even if target already exists")
        p.add_argument("--dry-run", action="store_true", help="Show planned actions and license gates without downloading")
        p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output")

    args = ap.parse_args(argv)
    if args.subcmd is None or args.subcmd == "status":
        try:
            rows = weights_status(
                arm=getattr(args, "arm", None),
                engine=getattr(args, "engine", "all"),
                weights_dir=getattr(args, "weights_dir", None),
                include_optional=True,
            )
        except (ArmNotFoundError, EngineNotFoundError, ValueError) as exc:
            return _emit_error(exc, as_json=bool(getattr(args, "as_json", False)))
        if getattr(args, "as_json", False):
            print(json.dumps(rows, indent=2))
            return 0
        print("vBio Weights (model weights remain governed by their original upstream licenses):")
        if not rows:
            print('  (no weight artifacts found; install an arm such as `pip install "vbio-core[prot]"`)')
            return 0
        for r in rows:
            tag = "READY  " if r.get("ready") else ("RAW    " if r.get("raw_present") else "MISSING")
            gate = " [--accept-license]" if r.get("requires_license_acceptance") else ""
            arm_tag = r.get("arm", "?")
            lic = r.get("license", "")
            engs = ", ".join(r.get("engines", ()))
            print(f"  [{tag}] [{arm_tag}] {r['id']:20s} | {r.get('detail', ''):20s} | {lic}{gate} | engines: {engs}")
        return 0

    try:
        actions = setup_weights(
            arm=args.arm,
            engine=args.engine,
            artifacts=args.artifact,
            weights_dir=args.weights_dir,
            include_optional=args.include_optional,
            download_only=bool(getattr(args, "download_only", False)),
            pack_only=(args.subcmd == "pack"),
            keep_raw=not bool(getattr(args, "remove_raw", False)),
            force=args.force,
            dry_run=args.dry_run,
            accept_license=bool(getattr(args, "accept_license", False)),
        )
    except (
        ArmNotFoundError,
        EngineNotFoundError,
        LicenseAcceptanceRequiredError,
        ValueError,
        FileNotFoundError,
        ImportError,
        RuntimeError,
    ) as exc:
        return _emit_error(exc, as_json=bool(getattr(args, "as_json", False)))

    if getattr(args, "as_json", False):
        print(json.dumps(actions, indent=2))
        return 0

    for act in actions:
        arm_tag = act.get("arm", "?")
        if act.get("action") == "skip_ready":
            print(f"  [READY]   [{arm_tag}] {act['id']:20s} -> {act.get('target', '')} ({act.get('detail', '')})")
        elif act.get("action") == "dry_run":
            gate = " [REQUIRES --accept-license]" if act.get("requires_license_acceptance") else ""
            lic = act.get("license", "")
            dl = f"download({act['url']})" if act.get("download") else f"local({act.get('source_path', '')})"
            print(f"  [DRY-RUN] [{arm_tag}] {act['id']:20s} | {lic}{gate} | {dl} -> {act.get('target', '')}")
        else:
            print(f"  [DONE]    [{arm_tag}] {act['id']:20s} -> {act.get('target', '')}")
    return 0


def _run_hub_cli(argv: list[str]) -> int:
    extra_args: list[str] = []
    if "--" in argv:
        split_idx = argv.index("--")
        hub_argv = argv[:split_idx]
        extra_args = argv[split_idx + 1 :]
    else:
        hub_argv = argv

    ap = argparse.ArgumentParser(
        prog="vbio run",
        description=(
            "Run any engine across installed vBio arms under the 3-mode execution contract "
            "(--fast | --exact | --upstream). Additional arm/engine flags are forwarded to the owning arm."
        ),
    )
    ap.add_argument("--engine", "-e", type=str, default=None, help="Engine ID (e.g. vprot-rfantibody, vprot-mpnn)")
    ap.add_argument("--arm", type=str, default=None, help="Optional arm selector (auto-detected from --engine)")
    ap.add_argument("--config", "-c", type=Path, default=None, help="Optional JSON/YAML job config file")
    ap.add_argument("--out-dir", "-o", type=Path, default=None, help="Output directory (required unless in --config)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Root weights directory")

    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--fast", action="store_true", help="Native Tensor Core / MPS / MFMA fast mode (default)")
    mode_grp.add_argument("--exact", action="store_true", help="Native strict IEEE FP32 oracle parity mode")
    mode_grp.add_argument(
        "--upstream",
        action="store_true",
        help="Direct passthrough to official upstream reference implementation under its upstream license",
    )

    ap.add_argument(
        "--accept-license",
        action="store_true",
        help="Accept upstream non-commercial or source-available license terms when required",
    )
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs, resolve command, and exit without GPU work")
    ap.add_argument("--json", dest="as_json", action="store_true", help="Emit RunResult as JSON")

    args, remaining = ap.parse_known_args(hub_argv)

    cfg: dict[str, Any] = {}
    if args.config is not None:
        try:
            cfg = dict(load_job_config(args.config))
        except (FileNotFoundError, ImportError, ValueError) as exc:
            return _emit_error(exc, as_json=args.as_json)

    engine = args.engine or cfg.pop("engine", None)
    if not engine:
        ap.error("Provide --engine <engine> or set 'engine' in --config.")

    arm_name = args.arm or cfg.pop("arm", None)
    out_dir = args.out_dir or cfg.pop("out_dir", None)
    if not out_dir:
        ap.error("Provide --out-dir <dir> or set 'out_dir' in --config.")

    weights_dir = args.weights_dir or cfg.pop("weights_dir", None)

    if args.upstream:
        mode = "upstream"
    elif args.exact:
        mode = "exact"
    elif args.fast:
        mode = "fast"
    else:
        mode = str(cfg.pop("mode", cfg.pop("precision", "fast")))

    dry_run = bool(args.dry_run or cfg.pop("dry_run", False))
    accept_license = bool(args.accept_license or cfg.pop("accept_license", False))

    # Resolve the owning arm first so we can delegate arm-specific CLI flag parsing cleanly
    reg = get_registry()
    try:
        resolved_arm, canonical_engine, plugin = reg.resolve_engine(
            str(engine),
            arm=str(arm_name) if arm_name else None,
            weights_dir=Path(weights_dir) if weights_dir is not None else None,
        )
    except (ArmNotFoundError, EngineNotFoundError) as exc:
        return _emit_error(exc, as_json=args.as_json)

    kwargs: dict[str, Any] = dict(cfg)
    if remaining:
        parse_hook = getattr(plugin, "parse_run_args", None)
        if callable(parse_hook):
            try:
                parsed_kw, hook_extra = parse_hook(remaining)
            except (SystemExit, ValueError) as exc:
                if isinstance(exc, SystemExit):
                    return int(exc.code) if isinstance(exc.code, int) else EXIT_USAGE
                return _emit_error(exc, as_json=args.as_json)
            kwargs.update(parsed_kw)
            if hook_extra:
                extra_args = [*hook_extra, *extra_args]
        else:
            parsed_kw, pos_extra = _parse_generic_run_args(remaining)
            kwargs.update(parsed_kw)
            if pos_extra:
                extra_args = [*pos_extra, *extra_args]

    if extra_args:
        merged_extra = list(kwargs.get("extra_args", []))
        merged_extra.extend(extra_args)
        kwargs["extra_args"] = merged_extra

    try:
        res = hub_run(
            canonical_engine,
            out_dir=Path(out_dir),
            mode=mode,
            arm=resolved_arm,
            weights_dir=Path(weights_dir) if weights_dir is not None else None,
            dry_run=dry_run,
            accept_license=accept_license,
            registry=reg,
            **kwargs,
        )
    except (
        ArmNotFoundError,
        EngineNotFoundError,
        LicenseAcceptanceRequiredError,
        UpstreamNotAvailableError,
        ValueError,
        FileNotFoundError,
        ImportError,
        RuntimeError,
    ) as exc:
        return _emit_error(exc, as_json=args.as_json)

    if args.as_json:
        print(json.dumps(res.to_dict(), indent=2))
        return int(res.exit_code)

    if res.dry_run:
        print(
            f"[vbio run --dry-run] arm={res.arm} engine={res.engine} mode={res.mode} out_dir={res.out_dir}"
        )
        print(f"  command: {format_command(res.command)}")
        if res.metadata.get("upstream"):
            up = res.metadata["upstream"]
            print(f"  upstream: {up.get('repo_url', '')} ({up.get('license', '')})")
        print(f"  outputs: {json.dumps(res.artifacts)}")
    else:
        print(
            f"[vbio run] arm={res.arm} engine={res.engine} mode={res.mode} "
            f"candidates={len(res.candidates)} elapsed={res.elapsed_sec:.2f}s "
            f"summary={res.out_dir / 'vbio_run.json'}"
        )
    return int(res.exit_code)


def _extract_arm_flag(argv: list[str]) -> tuple[str | None, list[str]]:
    rest: list[str] = []
    arm: str | None = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--arm" and i + 1 < len(argv):
            arm = argv[i + 1].strip().lower()
            i += 2
            continue
        if tok.startswith("--arm="):
            arm = tok.split("=", 1)[1].strip().lower()
            i += 1
            continue
        rest.append(tok)
        i += 1
    return arm, rest


def _infer_serve_arm_from_preload(argv: list[str], serving_arms: dict[str, Any]) -> str | None:
    preload_val: str | None = None
    for i, tok in enumerate(argv):
        if tok == "--preload" and i + 1 < len(argv):
            preload_val = argv[i + 1]
            break
        if tok.startswith("--preload="):
            preload_val = tok.split("=", 1)[1]
            break
    if not preload_val:
        return None
    models = [m.strip() for m in preload_val.split(",") if m.strip()]
    if not models:
        return None
    reg = get_registry()
    matched_arms: set[str] = set()
    for m in models:
        try:
            arm_name, _, _ = reg.resolve_engine(m)
            if arm_name in serving_arms:
                matched_arms.add(arm_name)
        except Exception:
            return None
    return next(iter(matched_arms)) if len(matched_arms) == 1 else None


def _run_serve_cli(argv: list[str]) -> int:
    arm_opt, rest = _extract_arm_flag(argv)
    if arm_opt is None and rest and rest[0] in ("-h", "--help"):
        print(
            "usage: vbio serve [--arm <arm>] [arm-serve-options...]\n\n"
            "Launch the resident GPU serving daemon for an installed vBio arm.\n"
            "Pass `--arm <arm> --help` to inspect all flags of the selected arm's server."
        )
        return 0

    reg = get_registry()
    arms = reg.all_arms()
    serving_arms = {k: v for k, v in arms.items() if callable(getattr(v, "serve_cli", None))}

    if arm_opt is not None:
        try:
            plugin = reg.get(arm_opt)
        except ArmNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        serve_fn = getattr(plugin, "serve_cli", None)
        if not callable(serve_fn):
            print(f"Error: Arm {arm_opt!r} does not implement `serve_cli`.", file=sys.stderr)
            return 1
        return int(serve_fn(rest))

    if not serving_arms:
        print(
            'Error: No installed vBio arms provide a serving daemon. Install e.g. `pip install "vbio-core[prot]"`.',
            file=sys.stderr,
        )
        return 1

    if len(serving_arms) == 1:
        only_plugin = next(iter(serving_arms.values()))
        return int(only_plugin.serve_cli(rest))

    inferred = _infer_serve_arm_from_preload(rest, serving_arms)
    if inferred is not None:
        return int(serving_arms[inferred].serve_cli(rest))

    names = ", ".join(sorted(serving_arms.keys()))
    print(
        f"Error: Multiple serving arms installed ({names}). Specify `--arm <arm>` (e.g. `vbio serve --arm vprot`).",
        file=sys.stderr,
    )
    return 1


def _run_schema_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio schema",
        description="Emit self-describing agent tool & engine schemas (MCP, Gemini, OpenAI, or full JSON manifest).",
    )
    ap.add_argument(
        "--format",
        "-f",
        dest="fmt",
        choices=["mcp", "gemini", "openai", "json"],
        default="json",
        help="Output schema format (default: json)",
    )
    ap.add_argument("--arm", type=str, default=None, help="Filter engine schemas to a specific arm")
    ap.add_argument("--include-serve", action="store_true", help="Include resident `vbio serve` tool definitions")
    ap.add_argument("--read-only", action="store_true", help="Only include read-only inspection tools")
    args = ap.parse_args(argv)

    try:
        payload = export_tool_schemas(
            fmt=args.fmt,
            arm=args.arm,
            include_serve=args.include_serve,
            read_only=args.read_only,
            registry=get_registry(),
        )
    except (ArmNotFoundError, ValueError) as exc:
        return _emit_error(exc, as_json=True)
    print(json.dumps(payload, indent=2))
    return 0


def _run_mcp_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio mcp",
        description="Run the zero-dependency vBio Model Context Protocol (MCP) JSON-RPC 2.0 stdio server.",
    )
    ap.add_argument("--read-only", action="store_true", help="Expose only read-only discovery & inspection tools")
    ap.add_argument(
        "--allow-read-root",
        type=Path,
        action="append",
        default=[],
        help="Restrict file-reading tools (`vbio_inspect_structure`, serving `pdb_path`) to this directory (repeatable)",
    )
    ap.add_argument(
        "--allow-write-root",
        type=Path,
        action="append",
        default=[],
        help="Restrict mutating tool writes (`out_dir`, `weights_dir`, `out_path`) to this directory (repeatable)",
    )
    ap.add_argument(
        "--max-candidates",
        type=int,
        default=20,
        help="Maximum candidate/sequence items returned in MCP tool payloads (default: 20)",
    )
    ap.add_argument("--server-url", type=str, default=None, help="Optional running `vbio serve` URL to proxy serving tools")
    ap.add_argument(
        "--arm-url",
        type=str,
        action="append",
        default=[],
        help="Per-arm serving URL in `<arm>=<url>` format (repeatable, e.g. `vprot=http://127.0.0.1:8000`)",
    )
    ap.add_argument("--api-key", type=str, default=None, help="Optional Bearer token for connected `vbio serve` daemon(s)")
    ap.add_argument("--weights-dir", type=Path, default=None, help="Default weights root directory")
    args = ap.parse_args(argv)

    arm_urls: dict[str, str] = {}
    for entry in args.arm_url:
        if "=" not in entry:
            ap.error(f"--arm-url must have '<arm>=<url>' format, got {entry!r}")
        k, v = entry.split("=", 1)
        arm_urls[k.strip().lower()] = v.strip()

    cfg = MCPConfig(
        read_only=args.read_only,
        allow_read_roots=list(args.allow_read_root or []),
        allow_write_roots=list(args.allow_write_root or []),
        max_candidates=max(1, int(args.max_candidates)),
        server_url=args.server_url,
        arm_urls=arm_urls,
        api_key=args.api_key,
        weights_dir=args.weights_dir,
    )
    server = VBioMCPServer(cfg, registry=get_registry())
    return server.serve_stdio()


def _run_skill_cli(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="vbio skill",
        description="Print the bundled vBio agent playbook (`SKILL.md`) or an MCP host config snippet.",
    )
    ap.add_argument("--print-mcp-config", action="store_true", help="Emit ready-to-paste `mcpServers` JSON config")
    ap.add_argument("--server-url", type=str, default=None, help="Include `--server-url` in printed MCP config")
    ap.add_argument("--read-only", action="store_true", help="Include `--read-only` in printed MCP config")
    ap.add_argument("--allow-read-root", type=Path, action="append", default=[], help="Include `--allow-read-root` in printed MCP config")
    ap.add_argument("--allow-write-root", type=Path, action="append", default=[], help="Include `--allow-write-root` in printed MCP config")
    args = ap.parse_args(argv)

    if args.print_mcp_config:
        cfg = build_mcp_client_config(
            server_url=args.server_url,
            read_only=args.read_only,
            allow_read_roots=list(args.allow_read_root or []),
            allow_write_roots=list(args.allow_write_root or []),
        )
        print(json.dumps(cfg, indent=2))
        return 0
    print(get_skill_text(), end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "info":
        return _run_info_cli(raw[1:])
    if raw and raw[0] == "arms":
        return _run_arms_cli(raw[1:])
    if raw and raw[0] == "engines":
        return _run_engines_cli(raw[1:])
    if raw and raw[0] == "weights":
        return _run_weights_cli(raw[1:])
    if raw and raw[0] == "run":
        return _run_hub_cli(raw[1:])
    if raw and raw[0] == "serve":
        return _run_serve_cli(raw[1:])
    if raw and raw[0] == "mcp":
        return _run_mcp_cli(raw[1:])
    if raw and raw[0] == "schema":
        return _run_schema_cli(raw[1:])
    if raw and raw[0] == "skill":
        return _run_skill_cli(raw[1:])

    ap = argparse.ArgumentParser(
        prog="vbio",
        description="vBio: Universal pure-Python umbrella Hub for biomolecular GPU inference, design, and serving.",
    )
    ap.add_argument("--version", action="version", version=f"vBio {__version__}")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Print host hardware (CUDA/ROCm/Metal), installed arms, and readiness")
    sub.add_parser("arms", help="List installed `vbio.arms` plugins and ecosystem install hints")
    sub.add_parser("engines", help="List registered engines across installed arms")
    sub.add_parser("weights", help="Inspect and opt-in install model weights with upstream license gating")
    sub.add_parser("run", help="Run any engine under the 3-mode contract (--fast | --exact | --upstream)")
    sub.add_parser("serve", help="Launch resident GPU serving daemon for an installed arm")
    sub.add_parser("mcp", help="Run zero-dependency MCP JSON-RPC 2.0 stdio server for AIxBio agents")
    sub.add_parser("schema", help="Export self-describing tool & engine schemas (mcp, gemini, openai, json)")
    sub.add_parser("skill", help="Print bundled agent playbook (SKILL.md) or MCP client config")

    args = ap.parse_args(raw)
    if args.cmd is None:
        return _run_info_cli([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
