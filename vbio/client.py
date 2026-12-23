"""Zero-dependency HTTP/1.1 + SSE client (`VBioClient`) for vBio serving daemons."""
from __future__ import annotations

import http.client
import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterator

from vbio.types import Complex, Sequence, Structure

_LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})


def _is_loopback_host(host: str | None) -> bool:
    """True for `localhost`-style names and any 127.0.0.0/8 or ::1 literal."""
    if not host:
        return False
    h = host.strip("[]").rstrip(".").lower()
    if h in _LOOPBACK_NAMES or h.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _validate_base_url(url: str) -> tuple[str, urllib.parse.SplitResult]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"base_url must use http:// or https:// scheme, got {url!r}")
    return url.rstrip("/"), parsed


class VBioClientError(RuntimeError):
    """Raised when a vBio serving HTTP call returns a non-2xx status."""

    def __init__(self, status: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message
        self.body = body


class VBioClient:
    """Pure-stdlib typed Python client for one or more resident vBio arm servers.

    Supports both single-server usage and multi-arm routing:

    Examples:
        >>> with VBioClient("http://127.0.0.1:8000") as client:
        ...     print(client.health())
        >>> with VBioClient(arms={"vprot": "http://127.0.0.1:8000", "vdna": "http://127.0.0.1:8001"}) as client:
        ...     print(client.health(arm="vprot"))
        ...     print(client.health(arm="vdna"))
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        arms: dict[str, str] | None = None,
        default_arm: str | None = None,
        timeout_s: float = 300.0,
        api_key: str | None = None,
        arm_api_keys: dict[str, str] | None = None,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.api_key = api_key
        self._arm_api_keys: dict[str, str] = {
            k.strip().lower(): v for k, v in (arm_api_keys or {}).items()
        }
        self._arm_urls: dict[str, str] = {}
        self._openers: dict[str, urllib.request.OpenerDirector] = {}

        if arms:
            for k, url in arms.items():
                arm_key = k.strip().lower()
                clean, parsed = _validate_base_url(url)
                self._arm_urls[arm_key] = clean
                self._openers[clean] = self._make_opener(parsed.hostname)

        if base_url is not None:
            clean, parsed = _validate_base_url(base_url)
            self.base_url: str | None = clean
            self._openers[clean] = self._make_opener(parsed.hostname)
        elif not self._arm_urls:
            clean, parsed = _validate_base_url("http://127.0.0.1:8000")
            self.base_url = clean
            self._openers[clean] = self._make_opener(parsed.hostname)
        else:
            self.base_url = None

        if default_arm is not None:
            dkey = default_arm.strip().lower()
            if dkey not in self._arm_urls:
                raise ValueError(f"default_arm {default_arm!r} not in configured arms {sorted(self._arm_urls)}")
            self.default_arm: str | None = dkey
        elif len(self._arm_urls) == 1 and self.base_url is None:
            self.default_arm = next(iter(self._arm_urls))
        else:
            self.default_arm = None

    @staticmethod
    def _make_opener(hostname: str | None) -> urllib.request.OpenerDirector:
        if _is_loopback_host(hostname):
            return urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener()

    def __enter__(self) -> "VBioClient":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        return None

    def _resolve_target(self, arm: str | None = None, model: str | None = None) -> tuple[str, str | None]:
        eff_arm = arm.strip().lower() if arm else None
        if eff_arm is None and model:
            low = model.strip().lower()
            if low.startswith("vprot-") and "vprot" in self._arm_urls:
                eff_arm = "vprot"
            elif (low.startswith("vdna-") or low.startswith("evo2")) and "vdna" in self._arm_urls:
                eff_arm = "vdna"
        if eff_arm is not None:
            if eff_arm not in self._arm_urls:
                if self.base_url is not None and not self._arm_urls:
                    return self.base_url, self.api_key
                raise KeyError(
                    f"No server URL configured for arm {arm!r} (configured: {sorted(self._arm_urls)})"
                )
            url = self._arm_urls[eff_arm]
            return url, self._arm_api_keys.get(eff_arm, self.api_key)
        if self.base_url is not None:
            return self.base_url, self.api_key
        if self.default_arm is not None:
            url = self._arm_urls[self.default_arm]
            return url, self._arm_api_keys.get(self.default_arm, self.api_key)
        raise ValueError(
            f"Multiple arm servers configured ({sorted(self._arm_urls)}); pass `arm=...` or set `default_arm`."
        )

    @staticmethod
    def _headers(api_key: str | None, *, accept: str = "application/json") -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": accept}
        if api_key:
            hdrs["Authorization"] = f"Bearer {api_key}"
        return hdrs

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        arm: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        base_url, api_key = self._resolve_target(arm=arm, model=model)
        url = f"{base_url}{path}"
        data = json.dumps(payload, allow_nan=False).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(api_key), method=method)
        opener = self._openers[base_url]
        try:
            with opener.open(req, timeout=timeout_s or self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                msg = str(parsed.get("error", raw)) if isinstance(parsed, dict) else raw
            except json.JSONDecodeError:
                parsed = raw
                msg = raw or str(exc)
            raise VBioClientError(int(exc.code), msg, parsed) from exc

    def stream_post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        arm: str | None = None,
        model: str | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """POST with `stream=True` and yield parsed Server-Sent Events `{"event": ..., "data": ...}`."""
        base_url, api_key = self._resolve_target(arm=arm, model=model)
        parsed_url = urllib.parse.urlsplit(f"{base_url}{path}")
        host = parsed_url.hostname or "127.0.0.1"
        port = parsed_url.port or (443 if parsed_url.scheme == "https" else 80)
        conn_cls = http.client.HTTPSConnection if parsed_url.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=timeout_s or self.timeout_s)
        try:
            body_obj = dict(payload)
            body_obj["stream"] = True
            body_bytes = json.dumps(body_obj, allow_nan=False).encode("utf-8")
            req_path = parsed_url.path + (f"?{parsed_url.query}" if parsed_url.query else "")
            conn.request(
                "POST",
                req_path,
                body=body_bytes,
                headers=self._headers(api_key, accept="text/event-stream"),
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_raw = resp.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(err_raw)
                    msg = str(parsed.get("error", err_raw)) if isinstance(parsed, dict) else err_raw
                except json.JSONDecodeError:
                    parsed = err_raw
                    msg = err_raw
                raise VBioClientError(int(resp.status), msg, parsed)

            event_name = "message"
            data_lines: list[str] = []

            def _make_event(ev: str, dlines: list[str]) -> dict[str, Any]:
                joined = "\n".join(dlines)
                try:
                    data_val: Any = json.loads(joined)
                except json.JSONDecodeError:
                    data_val = joined
                return {"event": ev, "data": data_val}

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    if data_lines:
                        yield _make_event(event_name, data_lines)
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        yield _make_event(event_name, data_lines)
                    event_name = "message"
                    data_lines = []
                elif line.startswith(":"):
                    continue
                elif line.startswith("event:"):
                    val = line[len("event:") :]
                    event_name = val[1:] if val.startswith(" ") else val
                elif line.startswith("data:"):
                    val = line[len("data:") :]
                    data_lines.append(val[1:] if val.startswith(" ") else val)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Standard Control & Telemetry Endpoints
    # ------------------------------------------------------------------

    def health(self, *, arm: str | None = None) -> dict[str, Any]:
        return self.request_json("GET", "/health", arm=arm)

    def models(self, *, arm: str | None = None) -> dict[str, Any]:
        return self.request_json("GET", "/v1/models", arm=arm)

    def metrics_text(self, *, arm: str | None = None) -> str:
        base_url, api_key = self._resolve_target(arm=arm)
        url = f"{base_url}/metrics"
        req = urllib.request.Request(url, headers=self._headers(api_key, accept="text/plain"), method="GET")
        try:
            with self._openers[base_url].open(req, timeout=self.timeout_s) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise VBioClientError(int(exc.code), raw or str(exc), raw) from exc

    def load_model(self, model: str, *, arm: str | None = None) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/models/{urllib.parse.quote(model, safe='')}/load",
            {},
            arm=arm,
            model=model,
        )

    def unload_model(self, model: str, *, force: bool = False, arm: str | None = None) -> dict[str, Any]:
        return self.request_json(
            "POST",
            f"/v1/models/{urllib.parse.quote(model, safe='')}/unload",
            {"force": force},
            arm=arm,
            model=model,
        )

    def trim_vmm(self, *, arm: str | None = None) -> dict[str, Any]:
        return self.request_json("POST", "/v1/models/trim", {}, arm=arm)

    # ------------------------------------------------------------------
    # Cross-Arm Inference & Design Endpoints
    # ------------------------------------------------------------------

    def fold(
        self,
        *,
        model: str = "vprot-boltz2",
        sequences: list[Any] | None = None,
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        out_path: str | Path | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, **extra}
        if sequences is not None:
            payload["sequences"] = [
                {"sequence": s.seq, "kind": s.molecule_type, **({"id": s.chain_id} if s.chain_id else {})}
                if isinstance(s, Sequence)
                else s
                for s in sequences
            ]
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        if out_path is not None:
            payload["out_path"] = str(out_path)
        return self.request_json("POST", "/v1/fold", payload, arm=arm, model=model)

    def inverse_fold(
        self,
        *,
        model: str = "vprot-mpnn",
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        structure: Structure | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, **extra}
        if structure is not None:
            if structure.content is not None and pdb is None:
                pdb = structure.content
            elif structure.path is not None and pdb_path is None:
                pdb_path = structure.path
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        return self.request_json("POST", "/v1/inverse-fold", payload, arm=arm, model=model)

    def embed(
        self,
        *,
        model: str = "vprot-esmc",
        sequence: str | Sequence | None = None,
        sequences: list[str | Sequence] | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model, **extra}
        if sequence is not None:
            payload["sequence"] = sequence.seq if isinstance(sequence, Sequence) else sequence
        if sequences is not None:
            payload["sequences"] = [s.seq if isinstance(s, Sequence) else s for s in sequences]
        return self.request_json("POST", "/v1/embed", payload, arm=arm, model=model)

    def relax(
        self,
        *,
        pdb: str | None = None,
        pdb_path: str | Path | None = None,
        structure: Structure | None = None,
        out_path: str | Path | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {**extra}
        if structure is not None:
            if structure.content is not None and pdb is None:
                pdb = structure.content
            elif structure.path is not None and pdb_path is None:
                pdb_path = structure.path
        if pdb is not None:
            payload["pdb"] = pdb
        if pdb_path is not None:
            payload["pdb_path"] = str(pdb_path)
        if out_path is not None:
            payload["out_path"] = str(out_path)
        return self.request_json("POST", "/v1/relax", payload, arm=arm, model="vprot-relax")

    def design(
        self,
        *,
        engine: str,
        arm: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.request_json("POST", "/v1/design", {"engine": engine, **kwargs}, arm=arm, model=engine)

    def design_stream(
        self,
        *,
        engine: str,
        arm: str | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, Any]]:
        return self.stream_post("/v1/design", {"engine": engine, **kwargs}, arm=arm, model=engine)

    def generate(
        self,
        *,
        prompt: str | Sequence,
        model: str | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "prompt": prompt.seq if isinstance(prompt, Sequence) else prompt,
            **extra,
        }
        if model is not None:
            payload["model"] = model
        return self.request_json("POST", "/v1/generate", payload, arm=arm, model=model)

    def score(
        self,
        *,
        sequence: str | Sequence,
        model: str | None = None,
        arm: str | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sequence": sequence.seq if isinstance(sequence, Sequence) else sequence,
            **extra,
        }
        if model is not None:
            payload["model"] = model
        return self.request_json("POST", "/v1/score", payload, arm=arm, model=model)

    # ------------------------------------------------------------------
    # Typed Response Extraction Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_sequences(response: dict[str, Any], *, molecule_type: str = "protein") -> list[Sequence]:
        """Lift raw JSON server responses into typed `Sequence` objects."""
        out: list[Sequence] = []
        raw_list = response.get("sequences") or response.get("designs") or []
        if isinstance(raw_list, list):
            for idx, item in enumerate(raw_list):
                if isinstance(item, str):
                    out.append(Sequence(seq=item, molecule_type=molecule_type, id=f"seq_{idx:04d}"))
                elif isinstance(item, dict):
                    seq_val = item.get("sequence") or item.get("seq")
                    if isinstance(seq_val, str) and seq_val:
                        scores = {
                            k: v
                            for k, v in item.items()
                            if k not in ("sequence", "seq", "id", "design_id", "chain_id")
                            and isinstance(v, (int, float))
                        }
                        out.append(
                            Sequence(
                                seq=seq_val,
                                molecule_type=molecule_type,
                                id=str(item.get("id") or item.get("design_id") or f"seq_{idx:04d}"),
                                chain_id=item.get("chain_id"),
                                scores=scores,
                            )
                        )
        elif isinstance(response.get("sequence"), str):
            out.append(Sequence(seq=response["sequence"], molecule_type=molecule_type))
        return out

    @staticmethod
    def extract_structure(response: dict[str, Any]) -> Structure | None:
        """Lift a structure-bearing JSON response into a typed `Structure` object."""
        pdb_text = response.get("pdb") or response.get("cif")
        out_path = response.get("out_path") or response.get("output_path") or response.get("structure_path")
        if pdb_text is None and out_path is None:
            return None
        path = Path(out_path) if out_path else None
        fmt = "cif" if response.get("cif") or (path and path.suffix.lower() in (".cif", ".mmcif")) else "pdb"
        scores = {k: v for k, v in response.items() if isinstance(v, (int, float))}
        return Structure(path=path, format=fmt, content=pdb_text, scores=scores)

    @staticmethod
    def extract_complex(response: dict[str, Any], *, molecule_type: str = "protein") -> Complex:
        """Lift a server response into a typed `Complex` object."""
        seqs = VBioClient.extract_sequences(response, molecule_type=molecule_type)
        st = VBioClient.extract_structure(response)
        scores = {k: v for k, v in response.items() if isinstance(v, (int, float))}
        return Complex(
            id=str(response.get("name") or response.get("id") or ""),
            sequences=seqs,
            structures=[st] if st is not None else [],
            scores=scores,
        )
