"""Unit tests for `importlib.metadata` arm discovery, registry, multi-arm hub, and 3-mode contract."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any, Sequence

import pytest

from vbio.hub import list_arms, list_engines, load_job_config, run, setup_weights, weights_status
from vbio.registry import ArmRegistry
from vbio.types import (
    ArmNotFoundError,
    EngineNotFoundError,
    LicenseAcceptanceRequiredError,
    UpstreamNotAvailableError,
)


class _DummyArm:
    api_version = 1

    def __init__(self, name: str, engine_prefix: str, modality: str, *, gated_weight: bool = False) -> None:
        self.name = name
        self.version = "0.9.0"
        self.description = f"Dummy {name} arm"
        self.modalities = (modality,)
        self.homepage = f"https://example.org/{name}"
        self._prefix = engine_prefix
        self._modality = modality
        self._gated_weight = gated_weight
        self.setup_calls: list[dict[str, Any]] = []
        self.run_calls: list[dict[str, Any]] = []
        self.serve_calls: list[list[str]] = []

    def upstream_specs(self) -> dict[str, dict[str, Any]]:
        return {
            f"{self._prefix}-model": {
                "engine": f"{self._prefix}-model",
                "arm": self.name,
                "repo_url": f"https://github.com/example/{self._prefix}",
                "license": "AlphaFold 3 Terms of Use (academic non-commercial)" if self._gated_weight else "MIT",
                "license_url": "https://example.org/LICENSE",
                "cli_command": (f"{self._prefix}-upstream",),
                "install_hint": f"pip install {self._prefix}-upstream",
            }
        }

    def list_engines(self, *, weights_dir: Path | None = None) -> dict[str, dict[str, Any]]:
        return {
            f"{self._prefix}-model": {
                "aliases": [f"{self._prefix}m"],
                "description": f"Dummy {self._prefix} engine",
                "modalities": [self._modality],
                "modes": ["fast", "exact", "upstream"],
                "ready": True,
            }
        }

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
    ) -> dict[str, Any]:
        self.run_calls.append(
            {
                "engine": engine,
                "out_dir": out_dir,
                "mode": mode,
                "dry_run": dry_run,
                "accept_license": accept_license,
                "kwargs": kwargs,
            }
        )
        if mode == "upstream" and not dry_run and kwargs.get("simulate_missing_upstream"):
            raise FileNotFoundError(f"Upstream binary for {engine} not installed.")
        return {
            "engine": engine,
            "mode": mode,
            "out_dir": str(out_dir),
            "exit_code": 0,
            "elapsed_sec": 0.01,
            "command": [engine, f"--{mode}"],
            "dry_run": dry_run,
            "artifacts": {"pdb": str(out_dir / "pred.pdb")},
            "candidates": [{"design_id": "c0", "sequence": "ACGT" if self._modality == "dna" else "MKTA"}],
            "metadata": {"kwargs": kwargs},
        }

    def weights_status(
        self,
        *,
        engine: str = "all",
        weights_dir: Path | None = None,
        include_optional: bool = True,
    ) -> list[dict[str, Any]]:
        lic = (
            "AlphaFold 3 Terms of Use (Google DeepMind, academic non-commercial)"
            if self._gated_weight
            else "MIT (Dummy)"
        )
        return [
            {
                "id": f"{self._prefix}_w0",
                "description": f"Weights for {self._prefix}-model",
                "engines": [f"{self._prefix}-model"],
                "required_for": [f"{self._prefix}-model"],
                "ready": False,
                "detail": "missing",
                "target_path": str((weights_dir or Path("weights")) / f"{self._prefix}.cudw"),
                "raw_present": False,
                "url": f"https://example.org/{self._prefix}.pt",
                "approx_size_mb": 100,
                "license": lic,
                "license_url": "https://example.org/LICENSE",
            }
        ]

    def setup_weights(
        self,
        *,
        engine: str = "all",
        artifacts: Sequence[str] | None = None,
        weights_dir: Path | None = None,
        include_optional: bool = False,
        download_only: bool = False,
        pack_only: bool = False,
        keep_raw: bool = True,
        force: bool = False,
        dry_run: bool = False,
        accept_license: bool = False,
    ) -> list[dict[str, Any]]:
        self.setup_calls.append({"engine": engine, "artifacts": artifacts, "dry_run": dry_run})
        row = self.weights_status(engine=engine, weights_dir=weights_dir)[0]
        return [
            {
                "id": row["id"],
                "action": "dry_run" if dry_run else "setup",
                "download": not pack_only,
                "url": row["url"],
                "target": row["target_path"],
                "license": row["license"],
                "license_url": row["license_url"],
            }
        ]

    def serve_cli(self, argv: list[str]) -> int:
        self.serve_calls.append(list(argv))
        return 0


def test_entry_point_discovery_and_fault_isolation(monkeypatch) -> None:
    good_arm = _DummyArm("vdummy", "vdummy", "protein")

    class _GoodEP:
        name = "vdummy"
        value = "vdummy.arm:get_arm"

        def load(self):
            return lambda: good_arm

    class _BrokenEP:
        name = "vbroken"
        value = "vbroken.arm:get_arm"

        def load(self):
            raise ImportError("missing native library")

    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [_GoodEP(), _BrokenEP()])
    reg = ArmRegistry()
    arms = reg.list_arms(include_uninstalled=True)

    assert arms["vdummy"]["installed"] is True
    assert arms["vdummy"]["version"] == "0.9.0"
    assert arms["vbroken"]["installed"] is False
    assert "ImportError" in arms["vbroken"]["error"]
    # Uninstalled ecosystem arms show install hints
    assert arms["vprot"]["installed"] is False
    assert "vbio-core[prot]" in arms["vprot"]["install_hint"]
    assert arms["vdna"]["installed"] is False
    assert "vbio-core[dna]" in arms["vdna"]["install_hint"]


def test_multi_arm_engine_resolution_and_uninstalled_hints(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [])
    reg = ArmRegistry()
    prot_arm = _DummyArm("vchem", "vchem", "small-molecule")
    dna_arm = _DummyArm("vdna", "vdna", "dna")
    reg.register(prot_arm)
    reg.register(dna_arm)

    all_eng = list_engines(registry=reg)
    assert set(all_eng.keys()) == {"vchem-model", "vdna-model"}
    assert all_eng["vchem-model"]["arm"] == "vchem"
    assert all_eng["vdna-model"]["arm"] == "vdna"

    dna_only = list_engines(modality="dna", registry=reg)
    assert list(dna_only.keys()) == ["vdna-model"]

    # Alias resolution & explicit arm:engine syntax
    assert reg.resolve_engine("vdnam")[0:2] == ("vdna", "vdna-model")
    assert reg.resolve_engine("vchem:vchem-model")[0:2] == ("vchem", "vchem-model")

    # Missing official arm gives install hint
    with pytest.raises(EngineNotFoundError, match=r'vbio-core\[prot\]'):
        reg.resolve_engine("vprot-rfantibody")

    with pytest.raises(ArmNotFoundError, match=r'vbio-core\[prot\]'):
        reg.get("vprot")


def test_three_mode_execution_and_upstream_gates(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [])
    reg = ArmRegistry()
    perm_arm = _DummyArm("vperm", "vperm", "protein", gated_weight=False)
    gated_arm = _DummyArm("vgated", "vgated", "dna", gated_weight=True)
    reg.register(perm_arm)
    reg.register(gated_arm)

    # Fast (default) & exact modes
    r_fast = run("vperm-model", out_dir=tmp_path / "fast", dry_run=True, registry=reg)
    assert r_fast.arm == "vperm"
    assert r_fast.mode == "fast"
    assert r_fast.command == ["vperm-model", "--fast"]

    r_exact = run("vperm-model", out_dir=tmp_path / "exact", precision="exact", registry=reg)
    assert r_exact.mode == "exact"
    assert (tmp_path / "exact" / "vbio_run.json").is_file()

    # Conflicting mode + precision raises ValueError
    with pytest.raises(ValueError, match="Conflicting"):
        run("vperm-model", out_dir=tmp_path / "bad", mode="fast", precision="exact", registry=reg)

    # Upstream dry-run succeeds even for gated arm (annotated with upstream spec)
    r_up_dry = run("vgated-model", out_dir=tmp_path / "up_dry", mode="upstream", dry_run=True, registry=reg)
    assert r_up_dry.mode == "upstream"
    assert r_up_dry.metadata["upstream"]["repo_url"] == "https://github.com/example/vgated"

    # Upstream live run for gated arm requires accept_license=True
    with pytest.raises(LicenseAcceptanceRequiredError, match="--accept-license"):
        run("vgated-model", out_dir=tmp_path / "up_live", mode="upstream", registry=reg)

    # With accept_license=True, missing upstream tool maps cleanly to UpstreamNotAvailableError
    with pytest.raises(UpstreamNotAvailableError) as exc_info:
        run(
            "vgated-model",
            out_dir=tmp_path / "up_live",
            mode="upstream",
            accept_license=True,
            simulate_missing_upstream=True,
            registry=reg,
        )
    assert exc_info.value.spec is not None
    assert exc_info.value.spec.engine == "vgated-model"

    # Live run infers DNA molecule type for sequences
    r_dna = run("vgated-model", out_dir=tmp_path / "dna_live", mode="fast", registry=reg)
    assert r_dna.sequences[0].seq == "ACGT"
    assert r_dna.sequences[0].molecule_type == "dna"


def test_weights_setup_enforces_license_gate_before_download(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [])
    reg = ArmRegistry()
    gated_arm = _DummyArm("vgated", "vgated", "protein", gated_weight=True)
    perm_arm = _DummyArm("vperm", "vperm", "protein", gated_weight=False)
    reg.register(gated_arm)
    reg.register(perm_arm)

    rows = weights_status(weights_dir=tmp_path, registry=reg)
    by_id = {r["id"]: r for r in rows}
    assert by_id["vperm_w0"]["requires_license_acceptance"] is False
    assert by_id["vgated_w0"]["requires_license_acceptance"] is True

    # Permissive artifact installs without accept_license
    acts_perm = setup_weights(artifacts=["vperm_w0"], weights_dir=tmp_path, registry=reg)
    assert acts_perm[0]["action"] == "setup"

    # Gated artifact dry-run succeeds and flags license requirement without downloading
    acts_dry = setup_weights(artifacts=["vgated_w0"], weights_dir=tmp_path, dry_run=True, registry=reg)
    assert acts_dry[0]["action"] == "dry_run"
    assert acts_dry[0]["requires_license_acceptance"] is True
    assert acts_dry[0]["license_accepted"] is False
    assert all(call["dry_run"] for call in gated_arm.setup_calls)

    # Gated artifact live setup blocks BEFORE invoking non-dry-run setup_weights on the arm
    gated_arm.setup_calls.clear()
    with pytest.raises(LicenseAcceptanceRequiredError, match="vgated_w0"):
        setup_weights(artifacts=["vgated_w0"], weights_dir=tmp_path, accept_license=False, registry=reg)
    assert all(call["dry_run"] for call in gated_arm.setup_calls)

    # Passing accept_license=True proceeds to download
    acts_ok = setup_weights(artifacts=["vgated_w0"], weights_dir=tmp_path, accept_license=True, registry=reg)
    assert acts_ok[0]["action"] == "setup"
    assert acts_ok[0]["license_accepted"] is True
    assert any(not call["dry_run"] for call in gated_arm.setup_calls)


def test_load_job_config_json(tmp_path: Path) -> None:
    cfg_file = tmp_path / "job.json"
    cfg_file.write_text('{"engine": "vperm-model", "out_dir": "out"}\n')
    assert load_job_config(cfg_file) == {"engine": "vperm-model", "out_dir": "out"}
