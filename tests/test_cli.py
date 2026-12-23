"""CLI unit tests for `vbio info|arms|engines|weights|run|serve`."""
from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

from vbio.cli import main as cli_main
from vbio.registry import ArmRegistry
from tests.test_registry_and_hub import _DummyArm


def _patch_registry(monkeypatch, *arms: _DummyArm) -> ArmRegistry:
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [])
    reg = ArmRegistry()
    for a in arms:
        reg.register(a)
    monkeypatch.setattr("vbio.cli.get_registry", lambda: reg)
    monkeypatch.setattr("vbio.hub.get_registry", lambda: reg)
    return reg


def test_cli_info_arms_engines(monkeypatch, capsys) -> None:
    arm = _DummyArm("vchem", "vchem", "small-molecule")
    _patch_registry(monkeypatch, arm)

    assert cli_main(["info", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["engines_summary"] == {"ready": 1, "total": 1}
    assert info["arms"]["vchem"]["installed"] is True

    assert cli_main(["arms"]) == 0
    arms_out = capsys.readouterr().out
    assert "vchem v0.9.0 [INSTALLED]" in arms_out
    assert "vprot [NOT INSTALLED]" in arms_out

    assert cli_main(["engines", "--json"]) == 0
    engs = json.loads(capsys.readouterr().out)
    assert "vchem-model" in engs
    assert engs["vchem-model"]["modes"] == ["fast", "exact", "upstream"]


def test_cli_weights_license_gating_and_dry_run(monkeypatch, capsys, tmp_path: Path) -> None:
    arm = _DummyArm("vgated", "vgated", "protein", gated_weight=True)
    _patch_registry(monkeypatch, arm)

    assert cli_main(["weights", "status", "--weights-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "[--accept-license]" in out
    assert "vgated_w0" in out

    # Dry-run succeeds without --accept-license
    assert cli_main(["weights", "setup", "--engine", "vgated-model", "--weights-dir", str(tmp_path), "--dry-run"]) == 0
    dry_out = capsys.readouterr().out
    assert "REQUIRES --accept-license" in dry_out

    # Live setup without --accept-license fails with semantic exit code 3 (LICENSE_REQUIRED)
    rc_blocked = cli_main(["weights", "setup", "--engine", "vgated-model", "--weights-dir", str(tmp_path)])
    assert rc_blocked == 3
    err = capsys.readouterr().err
    assert "--accept-license" in err

    # With --json, errors emit a structured machine-first envelope on stdout
    rc_blocked_json = cli_main(
        ["weights", "setup", "--engine", "vgated-model", "--weights-dir", str(tmp_path), "--json"]
    )
    assert rc_blocked_json == 3
    env = json.loads(capsys.readouterr().out)
    assert env["ok"] is False
    assert env["code"] == "LICENSE_REQUIRED"
    assert env["exit_code"] == 3
    assert env["details"]["artifacts"][0]["id"] == "vgated_w0"

    # Live setup with --accept-license succeeds (also tests `install` alias)
    rc_ok = cli_main(
        ["weights", "install", "--engine", "vgated-model", "--weights-dir", str(tmp_path), "--accept-license"]
    )
    assert rc_ok == 0
    assert "[DONE]" in capsys.readouterr().out


def test_cli_run_three_modes_config_and_generic_flags(monkeypatch, capsys, tmp_path: Path) -> None:
    arm = _DummyArm("vchem", "vchem", "small-molecule")
    _patch_registry(monkeypatch, arm)

    cfg = tmp_path / "job.json"
    cfg.write_text(json.dumps({"engine": "vchem-model", "out_dir": str(tmp_path / "out"), "seed": 7}))

    rc = cli_main(
        [
            "run",
            "--config",
            str(cfg),
            "--exact",
            "--dry-run",
            "--steps",
            "50",
            "--greedy",
            "--json",
            "--",
            "--raw-flag",
        ]
    )
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["arm"] == "vchem"
    assert parsed["mode"] == "exact"
    assert parsed["dry_run"] is True
    assert parsed["metadata"]["kwargs"]["seed"] == 7
    assert parsed["metadata"]["kwargs"]["steps"] == 50
    assert parsed["metadata"]["kwargs"]["greedy"] is True
    assert parsed["metadata"]["kwargs"]["extra_args"] == ["--raw-flag"]

    # Upstream dry-run via CLI
    rc_up = cli_main(
        ["run", "--engine", "vchem-model", "--out-dir", str(tmp_path / "up"), "--upstream", "--dry-run"]
    )
    assert rc_up == 0
    up_out = capsys.readouterr().out
    assert "mode=upstream" in up_out
    assert "https://github.com/example/vchem" in up_out


def test_cli_serve_dispatch_single_and_multi_arm(monkeypatch, capsys) -> None:
    arm1 = _DummyArm("vchem", "vchem", "small-molecule")
    _patch_registry(monkeypatch, arm1)

    # Single serving arm -> auto-dispatches without --arm
    assert cli_main(["serve", "--port", "9001"]) == 0
    assert arm1.serve_calls == [["--port", "9001"]]

    # Multiple serving arms -> requires --arm or disambiguating --preload
    arm2 = _DummyArm("vdna", "vdna", "dna")
    _patch_registry(monkeypatch, arm1, arm2)

    assert cli_main(["serve", "--port", "9001"]) == 1
    assert "Multiple serving arms" in capsys.readouterr().err

    assert cli_main(["serve", "--arm", "vdna", "--port", "9002"]) == 0
    assert arm2.serve_calls == [["--port", "9002"]]

    assert cli_main(["serve", "--preload", "vdna-model", "--port", "9003"]) == 0
    assert arm2.serve_calls[-1] == ["--preload", "vdna-model", "--port", "9003"]
