"""Live integration tests verifying `vbio` <-> `vprot` entry-point discovery and 3-mode contract."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import vbio
from vbio.cli import main as vbio_cli_main
from vbio.registry import ArmRegistry
from vbio.types import LicenseAcceptanceRequiredError, UpstreamNotAvailableError

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vprot") is None,
    reason="vprot arm not installed in this environment",
)


def test_vprot_auto_discovered_via_entry_points() -> None:
    reg = ArmRegistry()
    arms = reg.list_arms(include_uninstalled=False)
    assert "vprot" in arms, "Expected vprot to be auto-discovered via importlib.metadata vbio.arms entry point"
    assert arms["vprot"]["installed"] is True
    assert arms["vprot"]["source"].startswith("entry_point:")


def test_vbio_vprot_engines_weights_license_gate_and_three_modes(tmp_path: Path, capsys) -> None:
    engines = vbio.list_engines(arm="vprot", weights_dir=tmp_path)
    assert "vprot-rfantibody" in engines
    assert "vprot-boltzgen" in engines
    assert "vprot-mpnn" in engines
    assert "vprot-af3" in engines
    assert "vprot-esmc" in engines
    assert set(engines["vprot-rfantibody"]["modes"]) == {"fast", "exact", "upstream"}

    # Weights status annotates license gating accurately across vprot weights
    rows = {r["id"]: r for r in vbio.weights_status(arm="vprot", weights_dir=tmp_path)}
    assert rows["proteinmpnn"]["requires_license_acceptance"] is False
    assert rows["alphafold2"]["requires_license_acceptance"] is False
    assert rows["cf_af3"]["requires_license_acceptance"] is True
    assert rows["esmc_300m"]["requires_license_acceptance"] is True
    assert rows["complexa_binder"]["requires_license_acceptance"] is True

    # License gate blocks live setup of AlphaFold 3 checkpoint without --accept-license
    with pytest.raises(LicenseAcceptanceRequiredError, match="cf_af3"):
        vbio.setup_weights(engine="vprot-af3", weights_dir=tmp_path, accept_license=False)

    # Dry-run succeeds for gated weights and marks requires_license_acceptance
    dry_acts = vbio.setup_weights(engine="vprot-af3", weights_dir=tmp_path, dry_run=True)
    assert len(dry_acts) == 1
    assert dry_acts[0]["id"] == "cf_af3"
    assert dry_acts[0]["requires_license_acceptance"] is True

    # 3-mode dry-run via CLI (`--fast`, `--exact`, `--upstream`)
    for mode_flag, expected_mode in (("--fast", "fast"), ("--exact", "exact"), ("--upstream", "upstream")):
        rc = vbio_cli_main(
            [
                "run",
                "--engine",
                "vprot-rfantibody",
                "--out-dir",
                str(tmp_path / f"out_{expected_mode}"),
                "--weights-dir",
                str(tmp_path),
                "--target",
                str(tmp_path / "tgt.pdb"),
                "--framework",
                str(tmp_path / "fw.pdb"),
                "--design-loops",
                "H3:8",
                mode_flag,
                "--dry-run",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["arm"] == "vprot"
        assert payload["engine"] == "vprot-rfantibody"
        assert payload["mode"] == expected_mode
        assert payload["dry_run"] is True
        if expected_mode == "upstream":
            assert payload["metadata"]["upstream"]["repo_url"] == "https://github.com/RosettaCommons/RFantibody"

    # Live --upstream on a restricted engine without --accept-license hits license gate first
    with pytest.raises(LicenseAcceptanceRequiredError):
        vbio.run("vprot-af3", out_dir=tmp_path / "af3_up", mode="upstream", accept_license=False)

    # Live --upstream with --accept-license raises UpstreamNotAvailableError when upstream tool is absent
    if importlib.util.find_spec("alphafold3") is None:
        with pytest.raises(UpstreamNotAvailableError) as exc_info:
            vbio.run("vprot-af3", out_dir=tmp_path / "af3_up", mode="upstream", accept_license=True)
        assert exc_info.value.spec is not None
        assert "alphafold3" in exc_info.value.spec.repo_url
