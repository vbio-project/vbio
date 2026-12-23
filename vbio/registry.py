"""Plugin discovery and arm registry via `importlib.metadata` entry points (`vbio.arms`)."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

from vbio.types import ArmNotFoundError, ArmPlugin, EngineNotFoundError

ENTRY_POINT_GROUP = "vbio.arms"

# Informational catalog of official vBio ecosystem arms (never hard-imported).
# PyPI distributions follow the `vbio-*` namespace while exposing clean imports/CLIs (`vprot`, `vdna`, `vsc`).
KNOWN_ECOSYSTEM_ARMS: dict[str, dict[str, Any]] = {
    "vprot": {
        "package": "vbio-prot",
        "extra": "vbio-core[prot]",
        "modalities": ["protein", "antibody", "nanobody", "peptide", "all-atom"],
        "description": "Native GPU protein design, folding, inverse folding, pLM, and relaxation engines",
        "homepage": "https://github.com/vbio-project/vprot",
        "prefixes": ("vprot-",),
    },
    "vdna": {
        "package": "vbio-dna",
        "extra": "vbio-core[dna]",
        "modalities": ["dna", "genomics"],
        "description": "Native GPU genomic foundation model inference and serving (Evo 2 / StripedHyena2)",
        "homepage": "https://github.com/vbio-project/vdna",
        "prefixes": ("vdna-", "evo2"),
    },
    "vsc": {
        "package": "vbio-sc",
        "extra": "vbio-core[sc]",
        "modalities": ["single-cell", "transcriptomics"],
        "description": "Native GPU single-cell foundation model inference and serving",
        "homepage": "https://github.com/vbio-project/vsc",
        "prefixes": ("vsc-",),
    },
}


def _validate_arm_plugin(arm: Any, *, source: str) -> ArmPlugin:
    missing: list[str] = []
    for attr in ("name", "version", "description", "modalities"):
        if not hasattr(arm, attr):
            missing.append(attr)
    for method in ("list_engines", "run", "weights_status", "setup_weights"):
        if not callable(getattr(arm, method, None)):
            missing.append(f"{method}()")
    if missing:
        raise TypeError(
            f"Arm plugin from {source!r} does not satisfy the ArmPlugin protocol "
            f"(missing: {', '.join(missing)})."
        )
    return arm  # type: ignore[return-value]


class ArmRegistry:
    """Discovers and manages installed `vbio.arms` entry points and manual registrations."""

    def __init__(self, *, entry_point_group: str = ENTRY_POINT_GROUP) -> None:
        self._group = entry_point_group
        self._discovered = False
        self._ep_arms: dict[str, ArmPlugin] = {}
        self._ep_sources: dict[str, str] = {}
        self._manual_arms: dict[str, ArmPlugin] = {}
        self._load_errors: dict[str, str] = {}

    def discover(self, *, force: bool = False) -> None:
        if self._discovered and not force:
            return
        self._ep_arms.clear()
        self._ep_sources.clear()
        self._load_errors.clear()

        try:
            eps = importlib.metadata.entry_points(group=self._group)
        except Exception as exc:
            self._load_errors["<entry_points>"] = f"{type(exc).__name__}: {exc}"
            self._discovered = True
            return

        for ep in eps:
            try:
                loaded = ep.load()
                arm_obj = loaded() if callable(loaded) else loaded
                arm = _validate_arm_plugin(arm_obj, source=f"entry_point:{ep.name}={ep.value}")
                key = str(arm.name).strip().lower()
                if not key:
                    raise ValueError(f"Arm plugin from entry point {ep.name!r} has an empty name.")
                self._ep_arms[key] = arm
                self._ep_sources[key] = f"entry_point:{ep.value}"
            except Exception as exc:
                self._load_errors[ep.name] = f"{type(exc).__name__}: {exc}"

        self._discovered = True

    def refresh(self) -> None:
        """Re-scan `importlib.metadata` entry points while keeping manual registrations."""
        self.discover(force=True)

    def register(self, arm: ArmPlugin, *, replace: bool = True) -> None:
        """Programmatically register an arm plugin (useful for tests or custom local arms)."""
        validated = _validate_arm_plugin(arm, source="register_arm")
        key = str(validated.name).strip().lower()
        if not key:
            raise ValueError("Arm plugin name must be non-empty.")
        if not replace and key in self._manual_arms:
            raise ValueError(f"Arm {key!r} is already registered.")
        self._manual_arms[key] = validated

    def unregister(self, name: str) -> None:
        """Remove a manually registered arm (entry-point arms can be reloaded via `refresh()`)."""
        key = name.strip().lower()
        self._manual_arms.pop(key, None)

    def all_arms(self) -> dict[str, ArmPlugin]:
        self.discover()
        merged: dict[str, ArmPlugin] = dict(self._ep_arms)
        merged.update(self._manual_arms)
        return merged

    def load_errors(self) -> dict[str, str]:
        self.discover()
        return dict(self._load_errors)

    def get(self, name: str) -> ArmPlugin:
        key = name.strip().lower()
        arms = self.all_arms()
        if key in arms:
            return arms[key]
        hint = ""
        if key in KNOWN_ECOSYSTEM_ARMS:
            extra = KNOWN_ECOSYSTEM_ARMS[key]["extra"]
            hint = f' Install with: `pip install "{extra}"`.'
        installed = ", ".join(sorted(arms.keys())) or "none"
        raise ArmNotFoundError(
            f"vBio arm {name!r} is not installed or registered (installed: {installed}).{hint}"
        )

    def list_arms(self, *, include_uninstalled: bool = True) -> dict[str, dict[str, Any]]:
        """Return metadata for installed arms, load errors, and optional ecosystem install hints."""
        self.discover()
        arms = self.all_arms()
        out: dict[str, dict[str, Any]] = {}

        for key in sorted(arms.keys()):
            arm = arms[key]
            source = "manual" if key in self._manual_arms else self._ep_sources.get(key, "entry_point")
            info: dict[str, Any] = {
                "name": key,
                "installed": True,
                "version": str(getattr(arm, "version", "0.0.0")),
                "api_version": int(getattr(arm, "api_version", 1)),
                "description": str(getattr(arm, "description", "")),
                "modalities": list(getattr(arm, "modalities", ())),
                "homepage": str(getattr(arm, "homepage", "")),
                "source": source,
                "supports_serve": callable(getattr(arm, "serve_cli", None)),
            }
            out[key] = info

        for ep_name, err in sorted(self._load_errors.items()):
            key = ep_name.strip().lower()
            if key not in out:
                out[key] = {
                    "name": key,
                    "installed": False,
                    "error": err,
                    "source": f"entry_point:{ep_name}",
                }

        if include_uninstalled:
            for key, meta in sorted(KNOWN_ECOSYSTEM_ARMS.items()):
                if key not in out:
                    out[key] = {
                        "name": key,
                        "installed": False,
                        "version": None,
                        "description": meta["description"],
                        "modalities": list(meta["modalities"]),
                        "homepage": meta["homepage"],
                        "install_hint": f'pip install "{meta["extra"]}"',
                    }

        return out

    def resolve_engine(
        self,
        engine: str,
        *,
        arm: str | None = None,
        weights_dir: Path | None = None,
    ) -> tuple[str, str, ArmPlugin]:
        """Resolve `(arm_name, canonical_engine, arm_plugin)` for an engine ID or alias."""
        raw_eng = engine.strip()
        if not raw_eng:
            raise EngineNotFoundError("Engine identifier must be non-empty.")

        # Support explicit `<arm>:<engine>` prefix syntax
        explicit_arm = arm
        if explicit_arm is None and ":" in raw_eng:
            maybe_arm, rest = raw_eng.split(":", 1)
            if maybe_arm.strip().lower() in self.all_arms() or maybe_arm.strip().lower() in KNOWN_ECOSYSTEM_ARMS:
                explicit_arm = maybe_arm.strip().lower()
                raw_eng = rest.strip()

        if explicit_arm is not None:
            plugin = self.get(explicit_arm)
            arm_key = explicit_arm.strip().lower()
            canonical = _resolve_in_arm(plugin, raw_eng, weights_dir=weights_dir)
            if canonical is None:
                available = ", ".join(sorted(plugin.list_engines(weights_dir=weights_dir).keys())) or "none"
                raise EngineNotFoundError(
                    f"Unknown engine {raw_eng!r} in arm {arm_key!r}. Available engines: {available}"
                )
            return arm_key, canonical, plugin

        arms = self.all_arms()
        matches: list[tuple[str, str, ArmPlugin]] = []
        for arm_key, plugin in sorted(arms.items()):
            canonical = _resolve_in_arm(plugin, raw_eng, weights_dir=weights_dir)
            if canonical is not None:
                matches.append((arm_key, canonical, plugin))

        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            arm_names = ", ".join(m[0] for m in matches)
            raise EngineNotFoundError(
                f"Engine {raw_eng!r} is ambiguous across multiple arms ({arm_names}). "
                f"Specify `--arm <arm>` or `<arm>:{raw_eng}`."
            )

        # Helpful hint if engine prefix matches an uninstalled official arm
        lower = raw_eng.lower()
        for known_name, meta in KNOWN_ECOSYSTEM_ARMS.items():
            if known_name not in arms and any(lower.startswith(p) for p in meta["prefixes"]):
                raise EngineNotFoundError(
                    f"Engine {raw_eng!r} belongs to the {known_name!r} arm, which is not installed. "
                    f'Install it with: `pip install "{meta["extra"]}"`.'
                )

        if not arms:
            raise EngineNotFoundError(
                f"Unknown engine {raw_eng!r}: no vBio arms are installed. "
                'Install an arm such as `pip install "vbio-core[prot]"` or `pip install "vbio-core[dna]"`.'
            )

        all_known: list[str] = []
        for plugin in arms.values():
            try:
                all_known.extend(sorted(plugin.list_engines(weights_dir=weights_dir).keys()))
            except Exception:
                pass
        avail_str = ", ".join(all_known) if all_known else "none"
        raise EngineNotFoundError(
            f"Unknown engine {raw_eng!r} across installed arms ({', '.join(sorted(arms))}). "
            f"Available engines: {avail_str}"
        )


def _resolve_in_arm(
    plugin: ArmPlugin,
    engine: str,
    *,
    weights_dir: Path | None = None,
) -> str | None:
    norm_fn = getattr(plugin, "normalize_engine", None)
    if callable(norm_fn):
        try:
            return str(norm_fn(engine))
        except (ValueError, KeyError):
            pass

    key = engine.strip().lower()
    engines = plugin.list_engines(weights_dir=weights_dir)
    if key in engines:
        return key
    for canonical, info in engines.items():
        if canonical.lower() == key:
            return canonical
        aliases = [str(a).strip().lower() for a in info.get("aliases", ())]
        if key in aliases:
            return canonical
    return None


_DEFAULT_REGISTRY = ArmRegistry()


def get_registry() -> ArmRegistry:
    return _DEFAULT_REGISTRY


def register_arm(arm: ArmPlugin, *, replace: bool = True) -> None:
    """Register an arm plugin with the default global vBio registry."""
    _DEFAULT_REGISTRY.register(arm, replace=replace)


def unregister_arm(name: str) -> None:
    """Unregister a manually registered arm from the default global vBio registry."""
    _DEFAULT_REGISTRY.unregister(name)


def get_arm(name: str) -> ArmPlugin:
    """Retrieve a discovered or registered arm plugin by name."""
    return _DEFAULT_REGISTRY.get(name)


def refresh_arms() -> None:
    """Re-scan `importlib.metadata` entry points (`vbio.arms`)."""
    _DEFAULT_REGISTRY.refresh()
