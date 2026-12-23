"""Unified vBio Hub orchestration across all discovered `vbio.arms` plugins."""
from __future__ import annotations

import inspect
import json
import shlex
from pathlib import Path
from typing import Any, Sequence

from vbio.licenses import annotate_weight_row, check_license_gate, classify_license
from vbio.registry import ArmRegistry, get_registry
from vbio.types import (
    ArmPlugin,
    EngineNotFoundError,
    ExecutionMode,
    RunResult,
    UpstreamNotAvailableError,
    UpstreamSpec,
    coerce_run_result,
    normalize_mode,
)


def list_arms(
    *,
    include_uninstalled: bool = True,
    registry: ArmRegistry | None = None,
) -> dict[str, dict[str, Any]]:
    """List discovered vBio arms, load errors, and optional ecosystem install hints."""
    reg = registry or get_registry()
    return reg.list_arms(include_uninstalled=include_uninstalled)


def list_engines(
    *,
    arm: str | None = None,
    modality: str | None = None,
    weights_dir: Path | str | None = None,
    registry: ArmRegistry | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate engines across installed arms (optionally filtered by arm or modality)."""
    reg = registry or get_registry()
    w_dir = Path(weights_dir) if weights_dir is not None else None
    mod_filter = modality.strip().lower() if modality else None

    if arm is not None:
        selected_arms: dict[str, ArmPlugin] = {arm.strip().lower(): reg.get(arm)}
    else:
        selected_arms = reg.all_arms()

    out: dict[str, dict[str, Any]] = {}
    for arm_name, plugin in sorted(selected_arms.items()):
        engines = plugin.list_engines(weights_dir=w_dir)
        for eng_name, raw_info in engines.items():
            info = dict(raw_info)
            mods = [str(m) for m in info.get("modalities", ())]
            if mod_filter and mod_filter not in {m.lower() for m in mods}:
                continue
            modes = list(info.get("modes") or info.get("precision_modes") or ["fast", "exact"])
            entry = {
                "arm": arm_name,
                "engine": eng_name,
                "aliases": list(info.get("aliases", ())),
                "description": str(info.get("description", "")),
                "modalities": mods,
                "modes": modes,
                "ready": bool(info.get("ready", False)),
                **{
                    k: v
                    for k, v in info.items()
                    if k not in ("arm", "engine", "aliases", "description", "modalities", "modes", "ready")
                },
            }
            out_key = eng_name if eng_name not in out else f"{arm_name}:{eng_name}"
            out[out_key] = entry
    return out


def _select_arms_for_weights(
    *,
    arm: str | None,
    engine: str,
    artifacts: Sequence[str] | None,
    weights_dir: Path | None,
    reg: ArmRegistry,
) -> list[tuple[str, ArmPlugin, str, list[str] | None]]:
    """Map weight query/setup parameters to `(arm_name, plugin, engine_filter, artifact_ids)` tuples."""
    if arm is not None:
        plugin = reg.get(arm)
        arm_name = arm.strip().lower()
        eff_eng = engine
        if engine.strip().lower() != "all":
            try:
                _, eff_eng, _ = reg.resolve_engine(engine, arm=arm_name, weights_dir=weights_dir)
            except EngineNotFoundError:
                eff_eng = engine
        return [(arm_name, plugin, eff_eng, list(artifacts) if artifacts else None)]

    arms = reg.all_arms()
    if not arms:
        return []

    if artifacts:
        requested = [a.strip().lower() for a in artifacts]
        by_arm: dict[str, list[str]] = {}
        found_ids: set[str] = set()
        for arm_name, plugin in sorted(arms.items()):
            rows = plugin.weights_status(engine="all", weights_dir=weights_dir, include_optional=True)
            known_ids = {str(r.get("id", "")).strip().lower() for r in rows}
            matched = [aid for aid in requested if aid in known_ids]
            if matched:
                by_arm[arm_name] = matched
                found_ids.update(matched)
        missing = [aid for aid in requested if aid not in found_ids]
        if missing:
            raise ValueError(
                f"Unknown weight artifact(s) across installed arms: {', '.join(missing)}"
            )
        return [(arm_name, arms[arm_name], "all", ids) for arm_name, ids in by_arm.items()]

    if engine.strip().lower() == "all":
        return [(arm_name, plugin, "all", None) for arm_name, plugin in sorted(arms.items())]

    arm_name, canonical, plugin = reg.resolve_engine(engine, weights_dir=weights_dir)
    return [(arm_name, plugin, canonical, None)]


def weights_status(
    *,
    arm: str | None = None,
    engine: str = "all",
    weights_dir: Path | str | None = None,
    include_optional: bool = True,
    registry: ArmRegistry | None = None,
) -> list[dict[str, Any]]:
    """Inspect on-disk model weight readiness and upstream licenses across installed arms."""
    reg = registry or get_registry()
    w_dir = Path(weights_dir) if weights_dir is not None else None
    targets = _select_arms_for_weights(
        arm=arm,
        engine=engine,
        artifacts=None,
        weights_dir=w_dir,
        reg=reg,
    )
    rows: list[dict[str, Any]] = []
    for arm_name, plugin, eng_filter, _ in targets:
        arm_rows = plugin.weights_status(
            engine=eng_filter,
            weights_dir=w_dir,
            include_optional=include_optional,
        )
        for row in arm_rows:
            rows.append(annotate_weight_row(row, arm=arm_name))
    return rows


def _call_arm_setup_weights(
    plugin: ArmPlugin,
    *,
    engine: str,
    artifacts: Sequence[str] | None,
    weights_dir: Path | None,
    include_optional: bool,
    download_only: bool,
    pack_only: bool,
    keep_raw: bool,
    force: bool,
    dry_run: bool,
    accept_license: bool,
) -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "engine": engine,
        "artifacts": artifacts,
        "weights_dir": weights_dir,
        "include_optional": include_optional,
        "download_only": download_only,
        "pack_only": pack_only,
        "keep_raw": keep_raw,
        "force": force,
        "dry_run": dry_run,
    }
    try:
        sig = inspect.signature(plugin.setup_weights)
        params = sig.parameters
        if "accept_license" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            kwargs["accept_license"] = accept_license
    except (TypeError, ValueError):
        pass
    return list(plugin.setup_weights(**kwargs))


def setup_weights(
    *,
    arm: str | None = None,
    engine: str = "all",
    artifacts: Sequence[str] | None = None,
    weights_dir: Path | str | None = None,
    include_optional: bool = False,
    download_only: bool = False,
    pack_only: bool = False,
    keep_raw: bool = True,
    force: bool = False,
    dry_run: bool = False,
    accept_license: bool = False,
    registry: ArmRegistry | None = None,
) -> list[dict[str, Any]]:
    """Opt-in weight download & packing across arms with explicit upstream license gating."""
    if download_only and pack_only:
        raise ValueError("--download-only and --pack-only are mutually exclusive.")

    reg = registry or get_registry()
    w_dir = Path(weights_dir) if weights_dir is not None else None
    targets = _select_arms_for_weights(
        arm=arm,
        engine=engine,
        artifacts=artifacts,
        weights_dir=w_dir,
        reg=reg,
    )
    if not targets:
        raise RuntimeError(
            'No vBio arms are installed. Install an arm first (e.g. `pip install "vbio-core[prot]"`).'
        )

    # Preview planned actions via dry_run first so license gating evaluates the exact
    # artifact set that will actually be downloaded/installed (skipping already-ready items).
    pending_for_gate: list[dict[str, Any]] = []
    preview_by_arm: list[tuple[str, ArmPlugin, str, list[str] | None, list[dict[str, Any]]]] = []
    for arm_name, plugin, eng_filter, art_ids in targets:
        planned = _call_arm_setup_weights(
            plugin,
            engine=eng_filter,
            artifacts=art_ids,
            weights_dir=w_dir,
            include_optional=include_optional,
            download_only=download_only,
            pack_only=pack_only,
            keep_raw=keep_raw,
            force=force,
            dry_run=True,
            accept_license=accept_license,
        )
        annotated_plan = [annotate_weight_row(a, arm=arm_name) for a in planned]
        preview_by_arm.append((arm_name, plugin, eng_filter, art_ids, annotated_plan))
        for item in annotated_plan:
            if item.get("action") != "skip_ready" and item.get("download", True):
                pending_for_gate.append(item)

    if dry_run:
        dry_results: list[dict[str, Any]] = []
        for _, _, _, _, annotated_plan in preview_by_arm:
            for item in annotated_plan:
                entry = dict(item)
                entry["license_accepted"] = bool(
                    accept_license or not entry.get("requires_license_acceptance", False)
                )
                dry_results.append(entry)
        return dry_results

    if not pack_only and pending_for_gate:
        check_license_gate(
            pending_for_gate,
            accept_license=accept_license,
            context="download and install model weights",
        )

    results: list[dict[str, Any]] = []
    for arm_name, plugin, eng_filter, art_ids, _ in preview_by_arm:
        acts = _call_arm_setup_weights(
            plugin,
            engine=eng_filter,
            artifacts=art_ids,
            weights_dir=w_dir,
            include_optional=include_optional,
            download_only=download_only,
            pack_only=pack_only,
            keep_raw=keep_raw,
            force=force,
            dry_run=False,
            accept_license=accept_license,
        )
        for act in acts:
            entry = annotate_weight_row(act, arm=arm_name)
            entry["license_accepted"] = bool(
                accept_license or not entry.get("requires_license_acceptance", False)
            )
            results.append(entry)
    return results


def load_job_config(config_path: Path | str) -> dict[str, Any]:
    """Load a vBio job specification from JSON (stdlib) or YAML (optional `vbio[yaml]`)."""
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"Job config file not found: {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                'PyYAML is required to load .yaml/.yml job configs (install with `pip install "vbio-core[yaml]"` or use .json).'
            ) from exc
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Job config {p} must be a JSON/YAML object at top level.")
    return data


def _lookup_upstream_spec(plugin: ArmPlugin, arm_name: str, engine: str) -> UpstreamSpec | None:
    specs_fn = getattr(plugin, "upstream_specs", None)
    if not callable(specs_fn):
        return None
    specs = specs_fn()
    if not isinstance(specs, dict):
        return None
    raw = specs.get(engine)
    if raw is None:
        return None
    if isinstance(raw, UpstreamSpec):
        return raw
    if isinstance(raw, dict):
        return UpstreamSpec(
            engine=str(raw.get("engine", engine)),
            arm=str(raw.get("arm", arm_name)),
            repo_url=str(raw.get("repo_url", "")),
            license=str(raw.get("license", "")),
            license_url=str(raw.get("license_url", "")),
            cli_command=tuple(raw.get("cli_command", ())),
            python_module=raw.get("python_module"),
            install_hint=str(raw.get("install_hint", "")),
            description=str(raw.get("description", "")),
        )
    return None


def run(
    engine: str,
    *,
    out_dir: Path | str,
    mode: str | None = None,
    precision: str | None = None,
    arm: str | None = None,
    weights_dir: Path | str | None = None,
    dry_run: bool = False,
    accept_license: bool = False,
    registry: ArmRegistry | None = None,
    **kwargs: Any,
) -> RunResult:
    """Unified Python entrypoint to run any engine across all installed vBio arms.

    Supports the 3-mode execution contract:
      - ``mode="fast"`` (default): native Tensor Core / MPS / MFMA acceleration.
      - ``mode="exact"``: native strict IEEE FP32 oracle parity.
      - ``mode="upstream"``: direct passthrough to the official upstream reference implementation.
    """
    if mode is not None and precision is not None:
        m_norm = normalize_mode(mode)
        p_norm = normalize_mode(precision)
        if m_norm != p_norm:
            raise ValueError(
                f"Conflicting execution mode arguments: mode={mode!r} vs precision={precision!r}"
            )
        eff_mode: ExecutionMode = m_norm
    else:
        eff_mode = normalize_mode(mode if mode is not None else (precision or "fast"))

    reg = registry or get_registry()
    w_dir = Path(weights_dir) if weights_dir is not None else None
    out_path = Path(out_dir)

    arm_name, canonical_engine, plugin = reg.resolve_engine(engine, arm=arm, weights_dir=w_dir)

    upstream_spec: UpstreamSpec | None = None
    if eff_mode == "upstream":
        upstream_spec = _lookup_upstream_spec(plugin, arm_name, canonical_engine)
        if upstream_spec is not None and not dry_run:
            lic = classify_license(upstream_spec.license, upstream_spec.license_url)
            if lic.requires_acceptance:
                check_license_gate(
                    [
                        {
                            "id": canonical_engine,
                            "arm": arm_name,
                            "license": upstream_spec.license,
                            "license_url": upstream_spec.license_url,
                        }
                    ],
                    accept_license=accept_license,
                    context=f"run upstream reference for '{canonical_engine}'",
                )

    call_kwargs: dict[str, Any] = dict(kwargs)
    try:
        sig = inspect.signature(plugin.run)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "accept_license" in params or accepts_var_kw:
            call_kwargs["accept_license"] = accept_license
    except (TypeError, ValueError):
        call_kwargs["accept_license"] = accept_license

    try:
        raw_res = plugin.run(
            canonical_engine,
            out_dir=out_path,
            mode=eff_mode,
            weights_dir=w_dir,
            dry_run=dry_run,
            **call_kwargs,
        )
    except UpstreamNotAvailableError:
        raise
    except (FileNotFoundError, ImportError) as exc:
        if eff_mode == "upstream":
            raise UpstreamNotAvailableError(str(exc), spec=upstream_spec) from exc
        raise

    result = coerce_run_result(
        raw_res,
        arm=arm_name,
        engine=canonical_engine,
        mode=eff_mode,
        out_dir=out_path,
        modalities=getattr(plugin, "modalities", ()),
    )
    if eff_mode == "upstream" and upstream_spec is not None:
        result.metadata.setdefault("upstream", upstream_spec.to_dict())
    if not result.dry_run and result.exit_code == 0:
        result.write_summary()
    return result


def format_command(cmd: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(c)) for c in cmd)
