"""Typed cross-engine data structures, errors, and structural plugin protocol for vBio."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence as TypingSequence, runtime_checkable

ExecutionMode = Literal["fast", "exact", "upstream"]
VALID_MODES: tuple[ExecutionMode, ...] = ("fast", "exact", "upstream")

_STRUCTURE_EXTS: frozenset[str] = frozenset({".pdb", ".cif", ".mmcif", ".qv"})


def normalize_mode(mode: str) -> ExecutionMode:
    """Validate and normalize a 3-mode execution contract identifier."""
    key = mode.strip().lower()
    if key == "fast":
        return "fast"
    if key == "exact":
        return "exact"
    if key == "upstream":
        return "upstream"
    raise ValueError(
        f"Execution mode must be one of {VALID_MODES!r} ('fast', 'exact', or 'upstream'), got {mode!r}"
    )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VBioError(RuntimeError):
    """Base error raised by vBio Hub operations."""


class ArmNotFoundError(VBioError, KeyError):
    """Raised when a requested vBio arm is not installed or registered."""


class EngineNotFoundError(VBioError, ValueError):
    """Raised when a requested engine cannot be resolved across installed arms."""


class LicenseAcceptanceRequiredError(VBioError):
    """Raised when installing or running a restricted/custom-license model without `--accept-license`."""

    def __init__(self, message: str, *, artifacts: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.artifacts: list[dict[str, Any]] = list(artifacts or [])


class UpstreamNotAvailableError(VBioError):
    """Raised when `--upstream` mode is requested but the official upstream tool is not installed."""

    def __init__(self, message: str, *, spec: "UpstreamSpec | None" = None) -> None:
        super().__init__(message)
        self.spec = spec


# ---------------------------------------------------------------------------
# Licensing & Upstream Provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseInfo:
    """Structured upstream license classification for a weight artifact or upstream tool."""

    name: str
    url: str = ""
    spdx: str = ""
    requires_acceptance: bool = False
    commercial_ok: bool | None = None
    notice: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UpstreamSpec:
    """Metadata describing an official upstream reference implementation for `--upstream` mode."""

    engine: str
    arm: str
    repo_url: str
    license: str
    license_url: str = ""
    cli_command: tuple[str, ...] = ()
    python_module: str | None = None
    install_hint: str = ""
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["cli_command"] = list(self.cli_command)
        return data


# ---------------------------------------------------------------------------
# Typed Cross-Engine Bio Objects (Sequence, Structure, Complex)
# ---------------------------------------------------------------------------


@dataclass
class Sequence:
    """Standardized biological sequence (protein, DNA, or RNA) shared across vBio arms."""

    seq: str
    molecule_type: str = "protein"  # "protein" | "dna" | "rna"
    id: str = ""
    chain_id: str | None = None
    scores: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.seq)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Sequence":
        return cls(
            seq=str(data.get("seq", data.get("sequence", ""))),
            molecule_type=str(data.get("molecule_type", "protein")),
            id=str(data.get("id", data.get("design_id", ""))),
            chain_id=data.get("chain_id"),
            scores=dict(data.get("scores", {})),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Structure:
    """Standardized 3D macromolecular structure reference or inline content."""

    path: Path | None = None
    format: str = "pdb"  # "pdb" | "cif" | "mmcif" | "qv"
    content: str | None = None
    chains: list[str] = field(default_factory=list)
    scores: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["path"] = str(self.path) if self.path is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Structure":
        raw_path = data.get("path")
        path = Path(raw_path) if raw_path is not None else None
        fmt = str(data.get("format") or (path.suffix.lstrip(".").lower() if path else "pdb"))
        return cls(
            path=path,
            format=fmt,
            content=data.get("content"),
            chains=list(data.get("chains", [])),
            scores=dict(data.get("scores", {})),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Complex:
    """Standardized multi-entity biomolecular complex (sequences + structures + ligands)."""

    id: str = ""
    sequences: list[Sequence] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    ligands: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sequences": [s.to_dict() for s in self.sequences],
            "structures": [st.to_dict() for st in self.structures],
            "ligands": list(self.ligands),
            "scores": dict(self.scores),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Complex":
        return cls(
            id=str(data.get("id", "")),
            sequences=[
                s if isinstance(s, Sequence) else Sequence.from_dict(s)
                for s in data.get("sequences", [])
            ],
            structures=[
                st if isinstance(st, Structure) else Structure.from_dict(st)
                for st in data.get("structures", [])
            ],
            ligands=list(data.get("ligands", [])),
            scores=dict(data.get("scores", {})),
            metadata=dict(data.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Normalized Run Result
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    """Normalized return value across every vBio arm and execution mode."""

    arm: str
    engine: str
    mode: ExecutionMode
    out_dir: Path
    exit_code: int
    elapsed_sec: float
    command: list[str] = field(default_factory=list)
    dry_run: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    sequences: list[Sequence] = field(default_factory=list)
    structures: list[Structure] = field(default_factory=list)
    complexes: list[Complex] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_result: Any = field(default=None, repr=False, compare=False)

    @property
    def precision(self) -> str:
        """Backward-compatible alias mirroring `vprot.DesignResult.precision`."""
        return self.mode

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "engine": self.engine,
            "mode": self.mode,
            "out_dir": str(self.out_dir),
            "exit_code": int(self.exit_code),
            "elapsed_sec": float(self.elapsed_sec),
            "command": list(self.command),
            "dry_run": bool(self.dry_run),
            "artifacts": dict(self.artifacts),
            "candidates": list(self.candidates),
            "sequences": [s.to_dict() for s in self.sequences],
            "structures": [st.to_dict() for st in self.structures],
            "complexes": [c.to_dict() for c in self.complexes],
            "metadata": dict(self.metadata),
        }

    def write_summary(self, path: Path | None = None) -> Path:
        target = path or (self.out_dir / "vbio_run.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target


def _infer_molecule_type(arm: str, modalities: TypingSequence[str] = ()) -> str:
    mods = {str(m).strip().lower() for m in modalities}
    key = arm.strip().lower()
    if "rna" in mods or "rna" in key:
        return "rna"
    if "dna" in mods or "genomics" in mods or key == "vdna" or "dna" in key:
        return "dna"
    return "protein"


def _extract_typed_bio_objects(
    *,
    arm: str,
    artifacts: dict[str, str],
    candidates: list[dict[str, Any]],
    modalities: TypingSequence[str] = (),
) -> tuple[list[Sequence], list[Structure]]:
    mol_type = _infer_molecule_type(arm, modalities=modalities)
    sequences: list[Sequence] = []
    structures: list[Structure] = []

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        cid = str(cand.get("design_id") or cand.get("id") or f"cand_{idx:04d}")
        scores = dict(cand.get("scores", {})) if isinstance(cand.get("scores"), dict) else {}
        seq_val = cand.get("sequence") or cand.get("seq")
        if isinstance(seq_val, str) and seq_val:
            sequences.append(
                Sequence(
                    seq=seq_val,
                    molecule_type=mol_type,
                    id=cid,
                    scores=scores,
                )
            )
        chains = cand.get("chains")
        if isinstance(chains, dict):
            for ch_id, ch_seq in chains.items():
                if isinstance(ch_seq, str) and ch_seq:
                    sequences.append(
                        Sequence(
                            seq=ch_seq,
                            molecule_type=mol_type,
                            id=f"{cid}:{ch_id}",
                            chain_id=str(ch_id),
                            scores=scores,
                        )
                    )

    for key, val in artifacts.items():
        if not isinstance(val, str) or not val:
            continue
        p = Path(val)
        ext = p.suffix.lower()
        if ext in _STRUCTURE_EXTS:
            structures.append(
                Structure(
                    path=p,
                    format=ext.lstrip("."),
                    metadata={"artifact_key": key},
                )
            )

    return sequences, structures


def coerce_run_result(
    raw: Any,
    *,
    arm: str,
    engine: str,
    mode: ExecutionMode,
    out_dir: Path,
    modalities: TypingSequence[str] = (),
) -> RunResult:
    """Normalize an arm-native result (e.g. `vprot.DesignResult` or `dict`) into a `RunResult`."""
    if isinstance(raw, RunResult):
        return raw

    if isinstance(raw, dict):
        data = dict(raw)
    elif hasattr(raw, "to_dict") and callable(raw.to_dict):
        data = dict(raw.to_dict())
    else:
        data = {
            "engine": getattr(raw, "engine", engine),
            "out_dir": getattr(raw, "out_dir", out_dir),
            "exit_code": getattr(raw, "exit_code", 0),
            "elapsed_sec": getattr(raw, "elapsed_sec", 0.0),
            "command": getattr(raw, "command", []),
            "dry_run": getattr(raw, "dry_run", False),
            "artifacts": getattr(raw, "artifacts", {}),
            "candidates": getattr(raw, "candidates", []),
            "metadata": getattr(raw, "metadata", {}),
        }

    artifacts = {str(k): str(v) for k, v in dict(data.get("artifacts") or {}).items()}
    candidates = list(data.get("candidates") or [])
    raw_seqs = data.get("sequences")
    raw_structs = data.get("structures")
    raw_complexes = data.get("complexes")

    inferred_seqs, inferred_structs = _extract_typed_bio_objects(
        arm=arm,
        artifacts=artifacts,
        candidates=candidates,
        modalities=modalities,
    )
    sequences = (
        [s if isinstance(s, Sequence) else Sequence.from_dict(s) for s in raw_seqs]
        if raw_seqs
        else inferred_seqs
    )
    structures = (
        [st if isinstance(st, Structure) else Structure.from_dict(st) for st in raw_structs]
        if raw_structs
        else inferred_structs
    )
    complexes = (
        [c if isinstance(c, Complex) else Complex.from_dict(c) for c in raw_complexes]
        if raw_complexes
        else []
    )

    return RunResult(
        arm=str(data.get("arm") or arm),
        engine=str(data.get("engine") or engine),
        mode=normalize_mode(str(data.get("mode") or data.get("precision") or mode)),
        out_dir=Path(data.get("out_dir") or out_dir),
        exit_code=int(data.get("exit_code", 0)),
        elapsed_sec=float(data.get("elapsed_sec", 0.0)),
        command=[str(c) for c in (data.get("command") or [])],
        dry_run=bool(data.get("dry_run", False)),
        artifacts=artifacts,
        candidates=candidates,
        sequences=sequences,
        structures=structures,
        complexes=complexes,
        metadata=dict(data.get("metadata") or {}),
        raw_result=raw,
    )


# ---------------------------------------------------------------------------
# Structural Plugin Protocol (`vbio.arms` entry points)
# ---------------------------------------------------------------------------


@runtime_checkable
class ArmPlugin(Protocol):
    """Duck-typed protocol implemented by `vbio.arms` entry-point plugins.

    Arms do NOT need to import `vbio` or subclass anything; returning any object
    with these attributes and methods from a `[project.entry-points."vbio.arms"]`
    factory is sufficient for automatic discovery.
    """

    name: str
    version: str
    description: str
    modalities: tuple[str, ...]
    api_version: int

    def list_engines(self, *, weights_dir: Path | None = None) -> dict[str, dict[str, Any]]: ...

    def run(
        self,
        engine: str,
        *,
        out_dir: Path,
        mode: str = "fast",
        weights_dir: Path | None = None,
        dry_run: bool = False,
        accept_license: bool = False,
        **kwargs: Any,
    ) -> Any: ...

    def weights_status(
        self,
        *,
        engine: str = "all",
        weights_dir: Path | None = None,
        include_optional: bool = True,
    ) -> list[dict[str, Any]]: ...

    def setup_weights(
        self,
        *,
        engine: str = "all",
        artifacts: TypingSequence[str] | None = None,
        weights_dir: Path | None = None,
        include_optional: bool = False,
        download_only: bool = False,
        pack_only: bool = False,
        keep_raw: bool = True,
        force: bool = False,
        dry_run: bool = False,
        accept_license: bool = False,
    ) -> list[dict[str, Any]]: ...
