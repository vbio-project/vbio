"""Unit & integration tests for agent-native vBio (MCP server, schemas, artifacts, errors, skill)."""
from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path

import pytest

import vbio
from vbio.artifacts import inspect_structure_file, summarize_run_result
from vbio.cli import main as cli_main
from vbio.errors import (
    EXIT_LICENSE_REQUIRED,
    EXIT_RESOURCE_UNAVAILABLE,
    EXIT_SERVER_ERROR,
    EXIT_USAGE,
    format_error_envelope,
)
from vbio.mcp import MCP_PROTOCOL_VERSION, MCPConfig, VBioMCPServer
from vbio.registry import ArmRegistry
from vbio.schemas import export_tool_schemas
from vbio.types import (
    ArmNotFoundError,
    LicenseAcceptanceRequiredError,
    RunResult,
    Sequence,
    UpstreamNotAvailableError,
)
from tests.test_client import _start_test_server
from tests.test_registry_and_hub import _DummyArm


def _make_reg(*arms: _DummyArm) -> ArmRegistry:
    reg = ArmRegistry()
    reg._discovered = True  # skip live entry_points for isolated unit tests
    for a in arms:
        reg.register(a)
    return reg


def test_error_envelopes_and_semantic_exit_codes() -> None:
    lic_env = format_error_envelope(
        LicenseAcceptanceRequiredError("needs license", artifacts=[{"id": "cf_af3"}])
    )
    assert lic_env["ok"] is False
    assert lic_env["code"] == "LICENSE_REQUIRED"
    assert lic_env["exit_code"] == EXIT_LICENSE_REQUIRED
    assert lic_env["retryable"] is True
    assert lic_env["details"]["artifacts"] == [{"id": "cf_af3"}]

    up_env = format_error_envelope(UpstreamNotAvailableError("missing upstream"))
    assert up_env["code"] == "UPSTREAM_UNAVAILABLE"
    assert up_env["exit_code"] == EXIT_RESOURCE_UNAVAILABLE

    arm_env = format_error_envelope(ArmNotFoundError("no such arm"))
    assert arm_env["code"] == "ARM_NOT_FOUND"
    assert arm_env["exit_code"] == EXIT_USAGE

    srv_env = format_error_envelope(vbio.VBioClientError(503, "busy", {"error": "busy"}))
    assert srv_env["code"] == "SERVER_ERROR"
    assert srv_env["exit_code"] == EXIT_SERVER_ERROR
    assert srv_env["retryable"] is True


def test_inspect_structure_file_pdb_cif_and_quiver(tmp_path: Path) -> None:
    pdb = tmp_path / "complex.pdb"
    pdb.write_text(
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N\n"
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 90.00           C\n"
        "ATOM      3  CA  GLY A   2       2.500   1.000   0.000  1.00 88.00           C\n"
        "ATOM      4  CA  VAL B   1       5.000   0.000   0.000  1.00 85.00           C\n"
        "HETATM    5  O   HOH A 101       9.000   0.000   0.000  1.00 20.00           O\n"
    )
    pdb_info = inspect_structure_file(pdb)
    assert pdb_info["format"] == "pdb"
    assert pdb_info["atom_count"] == 4
    assert pdb_info["hetatm_count"] == 1
    assert pdb_info["chain_ids"] == ["A", "B"]
    assert pdb_info["residue_counts_by_chain"] == {"A": 3, "B": 1}

    cif = tmp_path / "pred.cif"
    cif.write_text(
        "data_pred\n"
        "loop_\n"
        "_atom_site.group_PDB\n"
        "_atom_site.auth_asym_id\n"
        "_atom_site.auth_seq_id\n"
        "ATOM A 1\n"
        "ATOM A 2\n"
        "ATOM B 1\n"
        "HETATM C 1\n"
    )
    cif_info = inspect_structure_file(cif)
    assert cif_info["format"] == "cif"
    assert cif_info["atom_count"] == 3
    assert cif_info["hetatm_count"] == 1
    assert cif_info["residue_counts_by_chain"] == {"A": 2, "B": 1, "C": 1}

    qv = tmp_path / "designs.qv"
    qv.write_text(
        "QV_TAG ab_0\nQV_SCORE ab_0 RF2_pLDDT=0.91|i_pAE=3.9\n"
        "QV_TAG ab_1\nQV_SCORE ab_1 RF2_pLDDT=0.84|i_pAE=5.2\n"
    )
    qv_info = inspect_structure_file(qv, max_entries=1)
    assert qv_info["format"] == "qv"
    assert qv_info["entry_count"] == 2
    assert qv_info["truncated"] is True
    assert qv_info["entries_preview"][0]["tag"] == "ab_0"


def test_summarize_run_result_bounds_candidates(tmp_path: Path) -> None:
    res = RunResult(
        arm="vprot",
        engine="vprot-mpnn",
        mode="fast",
        out_dir=tmp_path,
        exit_code=0,
        elapsed_sec=0.5,
        candidates=[{"design_id": f"d{i}"} for i in range(15)],
        sequences=[Sequence(seq="ACDE", id=f"s{i}") for i in range(15)],
    )
    summary = summarize_run_result(res, max_candidates=5)
    assert summary["total_candidates"] == 15
    assert summary["total_sequences"] == 15
    assert summary["truncated"] is True
    assert len(summary["candidates"]) == 5
    assert len(summary["sequences"]) == 5


def test_multi_format_tool_schemas_and_cli_skill(monkeypatch, capsys) -> None:
    arm = _DummyArm("vchem", "vchem", "small-molecule")
    reg = _make_reg(arm)

    mcp_tools = export_tool_schemas(fmt="mcp", include_serve=True, registry=reg)
    names = {t["name"] for t in mcp_tools}
    assert {"vbio_info", "vbio_list_engines", "vbio_run", "vbio_setup_weights", "vbio_inspect_structure", "vbio_fold"} <= names

    ro_tools = export_tool_schemas(fmt="mcp", include_serve=True, read_only=True, registry=reg)
    ro_names = {t["name"] for t in ro_tools}
    assert "vbio_info" in ro_names
    assert "vbio_run" not in ro_names
    assert "vbio_setup_weights" not in ro_names
    assert "vbio_fold" not in ro_names

    gemini_tools = export_tool_schemas(fmt="gemini", registry=reg)
    assert all("parameters" in t and "additionalProperties" not in t["parameters"] for t in gemini_tools)

    openai_tools = export_tool_schemas(fmt="openai", registry=reg)
    assert all(t["type"] == "function" and "name" in t["function"] for t in openai_tools)

    # CLI `vbio schema` & `vbio skill`
    monkeypatch.setattr("vbio.cli.get_registry", lambda: reg)
    assert cli_main(["schema", "--format", "mcp"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)

    assert cli_main(["skill"]) == 0
    skill_out = capsys.readouterr().out
    assert "vBio Agent Operating Playbook" in skill_out
    assert "--accept-license" in skill_out

    assert cli_main(["skill", "--print-mcp-config", "--read-only", "--server-url", "http://127.0.0.1:8000"]) == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["mcpServers"]["vbio"]["command"] == "vbio"
    assert cfg["mcpServers"]["vbio"]["args"] == ["mcp", "--read-only", "--server-url", "http://127.0.0.1:8000"]


def test_mcp_server_lifecycle_guardrails_stdio_and_serve_proxy(tmp_path: Path) -> None:
    gated = _DummyArm("vgated", "vgated", "protein", gated_weight=True)
    perm = _DummyArm("vperm", "vperm", "protein", gated_weight=False)
    reg = _make_reg(gated, perm)

    allowed_root = tmp_path / "allowed"
    allowed_root.mkdir()
    outside_dir = tmp_path / "outside"

    srv_http, url_http = _start_test_server("vprot")
    try:
        mcp = VBioMCPServer(
            MCPConfig(
                read_only=False,
                allow_write_roots=[allowed_root],
                max_candidates=2,
                server_url=url_http,
            ),
            registry=reg,
        )

        # 1. Initialize + ping + resources + prompts
        init_resp = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
        assert init_resp["result"]["serverInfo"]["name"] == "vbio"

        assert mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
        assert mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

        res_list = mcp.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})["result"]["resources"]
        assert any(r["uri"] == "vbio://skill" for r in res_list)

        skill_res = mcp.handle_message(
            {"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "vbio://skill"}}
        )["result"]["contents"][0]
        assert "vBio Agent Operating Playbook" in skill_res["text"]

        prompts = mcp.handle_message({"jsonrpc": "2.0", "id": 5, "method": "prompts/list"})["result"]["prompts"]
        assert any(p["name"] == "vbio-verify-parity" for p in prompts)

        # 2. Tool call: write-root violation blocked cleanly
        blocked_write = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "vbio_run",
                    "arguments": {"engine": "vperm-model", "out_dir": str(outside_dir), "mode": "fast"},
                },
            }
        )["result"]
        assert blocked_write["isError"] is True
        assert blocked_write["structuredContent"]["code"] == "PERMISSION_DENIED"

        # 3. Tool call: inside allowed_root succeeds
        ok_run = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "vbio_run",
                    "arguments": {"engine": "vperm-model", "out_dir": str(allowed_root / "job1"), "mode": "exact"},
                },
            }
        )["result"]
        assert ok_run["isError"] is False
        assert ok_run["structuredContent"]["mode"] == "exact"

        # 4. Tool call: license gate enforced in MCP with structured LICENSE_REQUIRED error
        lic_block = mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {
                    "name": "vbio_setup_weights",
                    "arguments": {"engine": "vgated-model", "weights_dir": str(allowed_root / "w")},
                },
            }
        )["result"]
        assert lic_block["isError"] is True
        assert lic_block["structuredContent"]["code"] == "LICENSE_REQUIRED"
        assert lic_block["structuredContent"]["exit_code"] == EXIT_LICENSE_REQUIRED

        # 5. Serving proxy tool call (`vbio_serve_health` & `vbio_fold`)
        health = mcp.handle_message(
            {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "vbio_serve_health", "arguments": {}}}
        )["result"]
        assert health["isError"] is False
        assert health["structuredContent"]["health"]["status"] == "ok"

        # 6. Stdio framing round-trip via StringIO
        stdin_buf = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "vbio_info", "arguments": {}}}) + "\n"
        )
        stdout_buf = io.StringIO()
        assert mcp.serve_stdio(stdin=stdin_buf, stdout=stdout_buf) == 0
        lines = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
        assert len(lines) == 2
        assert lines[0]["id"] == 10 and any(t["name"] == "vbio_fold" for t in lines[0]["result"]["tools"])
        assert lines[1]["id"] == 11 and lines[1]["result"]["structuredContent"]["ok"] is True

        # 7. Read-only MCP blocks mutating tools
        ro_mcp = VBioMCPServer(MCPConfig(read_only=True), registry=reg)
        ro_res = ro_mcp.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "vbio_run", "arguments": {"engine": "vperm-model", "out_dir": str(allowed_root)}},
            }
        )["result"]
        assert ro_res["isError"] is True
        assert ro_res["structuredContent"]["code"] == "PERMISSION_DENIED"

        # 8. --allow-read-root blocks structure reads outside allowed roots and permits reads inside
        in_pdb = allowed_root / "ok.pdb"
        in_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")
        out_pdb = tmp_path / "secret.pdb"
        out_pdb.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")

        rr_mcp = VBioMCPServer(MCPConfig(allow_read_roots=[allowed_root]), registry=reg)
        rr_bad = rr_mcp.handle_message(
            {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "vbio_inspect_structure", "arguments": {"path": str(out_pdb)}}}
        )["result"]
        assert rr_bad["isError"] is True
        assert rr_bad["structuredContent"]["code"] == "PERMISSION_DENIED"

        rr_ok = rr_mcp.handle_message(
            {"jsonrpc": "2.0", "id": 14, "method": "tools/call", "params": {"name": "vbio_inspect_structure", "arguments": {"path": str(in_pdb)}}}
        )["result"]
        assert rr_ok["isError"] is False
        assert rr_ok["structuredContent"]["atom_count"] == 1

        # 9. Content-Length framed JSON-RPC round-trip over stdio
        cl_body = json.dumps({"jsonrpc": "2.0", "id": 15, "method": "ping"})
        cl_in = io.StringIO(f"Content-Length: {len(cl_body.encode('utf-8'))}\r\n\r\n{cl_body}")
        cl_out = io.StringIO()
        assert rr_mcp.serve_stdio(stdin=cl_in, stdout=cl_out) == 0
        raw_cl = cl_out.getvalue()
        assert raw_cl.startswith("Content-Length: ")
        _, resp_body = raw_cl.split("\r\n\r\n", 1)
        assert json.loads(resp_body) == {"jsonrpc": "2.0", "id": 15, "result": {}}
    finally:
        srv_http.shutdown()


@pytest.mark.skipif(importlib.util.find_spec("vprot") is None, reason="vprot arm not installed")
def test_live_vprot_engine_schemas_exposed_via_vbio() -> None:
    manifest = export_tool_schemas(fmt="json", arm="vprot")
    eng_schemas = manifest["engine_schemas"]
    assert "vprot-rfantibody" in eng_schemas
    assert "target" in eng_schemas["vprot-rfantibody"]["properties"]
    assert "vprot-mpnn" in eng_schemas
    assert "vprot-boltz2" in eng_schemas
