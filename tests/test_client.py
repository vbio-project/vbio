"""Unit tests for pure-stdlib `VBioClient` (JSON RPC, auth, multi-arm routing, SSE streaming)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from vbio.client import VBioClient, VBioClientError
from vbio.types import Sequence, Structure


def _start_test_server(tag: str, *, required_key: str | None = None) -> tuple[ThreadingHTTPServer, str]:
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _check_auth(self) -> bool:
            if required_key and self.path != "/health":
                if self.headers.get("Authorization") != f"Bearer {required_key}":
                    self._send_json(401, {"error": "unauthorized"})
                    return False
            return True

        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "arm": tag})
            elif self.path == "/v1/models":
                self._send_json(200, {"models": [f"{tag}-m0"]})
            elif self.path == "/metrics":
                body = f'vbio_requests_total{{arm="{tag}"}} 1\n'.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if body.get("stream"):
                events = (
                    b"event: progress\ndata: {\"step\": 1}\n\n"
                    b"event: done\ndata: {\"arm\": \"" + tag.encode() + b"\", \"ok\": true}\n\n"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(events)))
                self.end_headers()
                self.wfile.write(events)
                return
            self._send_json(
                200,
                {
                    "arm": tag,
                    "path": self.path,
                    "echo": body,
                    "sequences": [{"id": "s0", "sequence": "MKTAYIAK", "score": 0.95}],
                    "pdb": "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n",
                },
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    host, port = srv.server_address
    return srv, f"http://{host}:{port}"


def test_vbio_client_single_and_multi_arm_rpc_and_sse() -> None:
    srv_prot, url_prot = _start_test_server("vprot", required_key="secret-prot")
    srv_dna, url_dna = _start_test_server("vdna")
    try:
        with VBioClient(
            arms={"vprot": url_prot, "vdna": url_dna},
            arm_api_keys={"vprot": "secret-prot"},
        ) as client:
            assert client.health(arm="vprot") == {"status": "ok", "arm": "vprot"}
            assert client.health(arm="vdna") == {"status": "ok", "arm": "vdna"}
            assert "vprot" in client.metrics_text(arm="vprot")

            # Auto-routing by model prefix (`vprot-*` vs `vdna-*`)
            fold_resp = client.fold(model="vprot-boltz2", sequences=[Sequence("ACDE", chain_id="A")])
            assert fold_resp["arm"] == "vprot"
            assert fold_resp["echo"]["sequences"] == [{"sequence": "ACDE", "kind": "protein", "id": "A"}]

            gen_resp = client.generate(model="vdna-evo2-1b", prompt=Sequence("ACGTACGT", molecule_type="dna"))
            assert gen_resp["arm"] == "vdna"
            assert gen_resp["echo"]["prompt"] == "ACGTACGT"

            # Typed object extraction
            seqs = client.extract_sequences(fold_resp)
            assert len(seqs) == 1 and seqs[0].seq == "MKTAYIAK"
            st = client.extract_structure(fold_resp)
            assert isinstance(st, Structure) and st.format == "pdb"
            cpx = client.extract_complex(fold_resp)
            assert len(cpx.sequences) == 1 and len(cpx.structures) == 1

            # SSE streaming
            events = list(client.design_stream(engine="vprot-rfantibody", num_designs=1))
            assert events == [
                {"event": "progress", "data": {"step": 1}},
                {"event": "done", "data": {"arm": "vprot", "ok": True}},
            ]

            # Ambiguous call without arm raises ValueError
            with pytest.raises(ValueError, match="Multiple arm servers"):
                client.health()

        # Unauthorized key raises VBioClientError(401)
        with VBioClient(url_prot, api_key="wrong") as bad_client:
            with pytest.raises(VBioClientError) as exc_info:
                bad_client.models()
            assert exc_info.value.status == 401
    finally:
        srv_prot.shutdown()
        srv_dna.shutdown()
