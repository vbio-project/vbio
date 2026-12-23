"""Unit tests for typed cross-engine bio objects, 3-mode validation, and license gating."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from vbio.licenses import annotate_weight_row, check_license_gate, classify_license
from vbio.types import (
    Complex,
    LicenseAcceptanceRequiredError,
    RunResult,
    Sequence,
    Structure,
    coerce_run_result,
    normalize_mode,
)


def test_normalize_mode_three_modes() -> None:
    assert normalize_mode("fast") == "fast"
    assert normalize_mode("  EXACT ") == "exact"
    assert normalize_mode("Upstream") == "upstream"
    with pytest.raises(ValueError, match="Execution mode"):
        normalize_mode("fp8")


def test_bio_objects_roundtrip() -> None:
    seq = Sequence(seq="MKTAYIAK", molecule_type="protein", id="binder_0", chain_id="B", scores={"plddt": 0.91})
    assert len(seq) == 8
    assert Sequence.from_dict(seq.to_dict()) == seq

    st = Structure(path=Path("/tmp/model.cif"), format="cif", chains=["A", "B"], scores={"iptm": 0.87})
    st_rt = Structure.from_dict(st.to_dict())
    assert st_rt.path == Path("/tmp/model.cif")
    assert st_rt.format == "cif"
    assert st_rt.chains == ["A", "B"]

    cpx = Complex(id="ab_ag", sequences=[seq], structures=[st], ligands=[{"smiles": "CCO"}], scores={"ranking": 0.9})
    cpx_rt = Complex.from_dict(cpx.to_dict())
    assert cpx_rt.id == "ab_ag"
    assert cpx_rt.sequences == [seq]
    assert cpx_rt.structures[0].path == Path("/tmp/model.cif")
    assert cpx_rt.ligands == [{"smiles": "CCO"}]


def test_coerce_run_result_lifts_arm_result_and_extracts_typed_objects(tmp_path: Path) -> None:
    @dataclass
    class FakeArmResult:
        engine: str
        out_dir: Path
        precision: str
        exit_code: int
        elapsed_sec: float
        command: list[str]
        dry_run: bool
        artifacts: dict[str, str]
        candidates: list[dict]
        metadata: dict

    raw = FakeArmResult(
        engine="vprot-boltzgen",
        out_dir=tmp_path,
        precision="exact",
        exit_code=0,
        elapsed_sec=1.5,
        command=["vprot-boltzgen", "--exact"],
        dry_run=False,
        artifacts={"structure": str(tmp_path / "out.cif"), "quiver": str(tmp_path / "designs.qv")},
        candidates=[{"design_id": "d0", "sequence": "ACDEFGH", "scores": {"pLDDT": 0.92}}],
        metadata={"gpu": "A100"},
    )
    res = coerce_run_result(raw, arm="vprot", engine="vprot-boltzgen", mode="exact", out_dir=tmp_path)
    assert isinstance(res, RunResult)
    assert res.arm == "vprot"
    assert res.mode == "exact"
    assert res.precision == "exact"
    assert res.raw_result is raw
    assert len(res.sequences) == 1
    assert res.sequences[0].seq == "ACDEFGH"
    assert res.sequences[0].molecule_type == "protein"
    assert len(res.structures) == 2
    assert {s.format for s in res.structures} == {"cif", "qv"}

    summary = res.write_summary()
    assert summary == tmp_path / "vbio_run.json"
    assert summary.is_file()
    assert "raw_result" not in res.to_dict()


def test_classify_license_permissive_vs_gated_and_fail_closed() -> None:
    # Permissive OSI / CC BY 4.0
    for text, expected_spdx in (
        ("MIT (RFantibody code & weights)", "MIT"),
        ("Apache-2.0 (ByteDance PXDesign)", "Apache-2.0"),
        ("BSD-3-Clause (Salesforce ProGen2)", "BSD-3-Clause"),
        ("CC BY 4.0 (Google DeepMind AlphaFold 2)", "CC-BY-4.0"),
    ):
        info = classify_license(text, "https://example.org/license")
        assert info.requires_acceptance is False, text
        assert info.spdx == expected_spdx
        assert info.commercial_ok is True

    # Restricted / non-commercial / source-available / custom model terms
    for text in (
        "AlphaFold 3 Terms of Use (Google DeepMind, academic non-commercial)",
        "Cambrian Open License (EvolutionaryScale ESM-C)",
        "Cambrian Open License / MIT (Biohub ESMFold2)",
        "Biohub ESM Model Terms & AUP (ESMC-6B)",
        "NVIDIA Open Model License Agreement (Proteina-Complexa)",
        "OpenDDE-v2 Community License (Aureka)",
        "BindCraft2 Source-Available License (Hosting-Restricted)",
        "",  # fail-closed on missing license
        "Some Custom Institutional Agreement v2",  # fail-closed on unknown license
    ):
        info = classify_license(text, "https://example.org/terms")
        assert info.requires_acceptance is True, text


def test_check_license_gate_blocks_until_accepted() -> None:
    rows = [
        annotate_weight_row(
            {"id": "proteinmpnn", "license": "MIT (ProteinMPNN)", "license_url": "https://mit"},
            arm="vprot",
        ),
        annotate_weight_row(
            {
                "id": "cf_af3",
                "license": "AlphaFold 3 Terms of Use (Google DeepMind, academic non-commercial)",
                "license_url": "https://af3.terms",
            },
            arm="vprot",
        ),
    ]
    assert rows[0]["requires_license_acceptance"] is False
    assert rows[1]["requires_license_acceptance"] is True

    # Permissive only -> passes without accept_license
    assert check_license_gate([rows[0]], accept_license=False) == []

    # Mixed permissive + gated -> raises LicenseAcceptanceRequiredError
    with pytest.raises(LicenseAcceptanceRequiredError) as exc_info:
        check_license_gate(rows, accept_license=False)
    assert "cf_af3" in str(exc_info.value)
    assert "--accept-license" in str(exc_info.value)
    assert len(exc_info.value.artifacts) == 1
    assert exc_info.value.artifacts[0]["id"] == "cf_af3"

    # Explicit acceptance passes and returns the gated artifacts
    gated = check_license_gate(rows, accept_license=True)
    assert len(gated) == 1
    assert gated[0]["id"] == "cf_af3"
