"""Context-window-safe artifact inspection and result summarization for AIxBio agents."""
from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from vbio.types import RunResult


def _inspect_pdb(path: Path, *, max_chains: int) -> dict[str, Any]:
    chains: dict[str, set[tuple[str, str]]] = {}
    atom_count = 0
    hetatm_count = 0
    models = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "MODEL":
                models += 1
            elif rec in ("ATOM", "HETATM"):
                if rec == "ATOM":
                    atom_count += 1
                else:
                    hetatm_count += 1
                chain_id = line[21].strip() if len(line) > 21 else ""
                chain_id = chain_id or "_"
                resseq = line[22:26].strip() if len(line) >= 26 else ""
                icode = line[26].strip() if len(line) > 26 else ""
                if chain_id in chains or len(chains) < max_chains:
                    chains.setdefault(chain_id, set()).add((resseq, icode))
    chain_summary = {ch: len(res) for ch, res in sorted(chains.items())}
    return {
        "format": "pdb",
        "models": max(models, 1) if (atom_count + hetatm_count) > 0 else 0,
        "atom_count": atom_count,
        "hetatm_count": hetatm_count,
        "chain_ids": list(chain_summary.keys()),
        "residue_counts_by_chain": chain_summary,
        "total_residues": sum(chain_summary.values()),
    }


def _inspect_cif(path: Path, *, max_chains: int) -> dict[str, Any]:
    headers: list[str] = []
    in_atom_loop = False
    chains: dict[str, set[str]] = {}
    atom_count = 0
    hetatm_count = 0
    group_idx = -1
    chain_idx = -1
    seq_idx = -1

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line == "loop_":
                headers = []
                in_atom_loop = False
                continue
            if line.startswith("_atom_site."):
                headers.append(line.split()[0])
                in_atom_loop = True
                if "_atom_site.group_PDB" in headers:
                    group_idx = headers.index("_atom_site.group_PDB")
                if "_atom_site.auth_asym_id" in headers:
                    chain_idx = headers.index("_atom_site.auth_asym_id")
                elif "_atom_site.label_asym_id" in headers:
                    chain_idx = headers.index("_atom_site.label_asym_id")
                if "_atom_site.auth_seq_id" in headers:
                    seq_idx = headers.index("_atom_site.auth_seq_id")
                elif "_atom_site.label_seq_id" in headers:
                    seq_idx = headers.index("_atom_site.label_seq_id")
                continue
            if line.startswith("_") or line.startswith("data_"):
                in_atom_loop = False
                continue
            if in_atom_loop and headers:
                try:
                    cols = shlex.split(line)
                except ValueError:
                    cols = line.split()
                if len(cols) < len(headers):
                    continue
                group = cols[group_idx] if 0 <= group_idx < len(cols) else "ATOM"
                if group == "HETATM":
                    hetatm_count += 1
                else:
                    atom_count += 1
                ch = cols[chain_idx] if 0 <= chain_idx < len(cols) else "_"
                seq = cols[seq_idx] if 0 <= seq_idx < len(cols) else ""
                if ch in chains or len(chains) < max_chains:
                    chains.setdefault(ch, set()).add(seq)

    chain_summary = {ch: len(res) for ch, res in sorted(chains.items())}
    return {
        "format": "cif",
        "atom_count": atom_count,
        "hetatm_count": hetatm_count,
        "chain_ids": list(chain_summary.keys()),
        "residue_counts_by_chain": chain_summary,
        "total_residues": sum(chain_summary.values()),
    }


def _inspect_quiver(path: Path, *, max_entries: int = 20) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    total = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("QV_TAG "):
                total += 1
                if cur is not None and len(entries) < max_entries:
                    entries.append(cur)
                tag = line[len("QV_TAG ") :].strip()
                cur = {"tag": tag, "scores": {}}
            elif line.startswith("QV_SCORE ") and cur is not None:
                payload = line[len("QV_SCORE ") :].strip()
                parts = payload.split(None, 1)
                score_str = parts[1] if (len(parts) == 2 and "=" not in parts[0]) else payload
                for tok in score_str.replace("|", " ").split():
                    if "=" not in tok:
                        continue
                    k, v = tok.split("=", 1)
                    try:
                        cur["scores"][k] = float(v)
                    except ValueError:
                        cur["scores"][k] = v
    if cur is not None and len(entries) < max_entries:
        entries.append(cur)
    return {
        "format": "qv",
        "entry_count": total,
        "entries_preview": entries,
        "truncated": total > len(entries),
    }


def inspect_structure_file(
    path: Path | str,
    *,
    max_chains: int = 64,
    max_entries: int = 20,
) -> dict[str, Any]:
    """Inspect a `.pdb`, `.cif`/`.mmcif`, or `.qv` file without dumping raw coordinates."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structure file not found: {p}")

    ext = p.suffix.lower()
    if ext == ".pdb":
        body = _inspect_pdb(p, max_chains=max_chains)
    elif ext in (".cif", ".mmcif"):
        body = _inspect_cif(p, max_chains=max_chains)
    elif ext == ".qv":
        body = _inspect_quiver(p, max_entries=max_entries)
    else:
        raise ValueError(
            f"Unsupported structure format {ext!r} for {p}. Expected .pdb, .cif, .mmcif, or .qv."
        )

    return {
        "path": str(p),
        "size_bytes": p.stat().st_size,
        **body,
    }


def summarize_run_result(
    result: RunResult,
    *,
    max_candidates: int = 20,
) -> dict[str, Any]:
    """Produce a bounded, context-window-safe dictionary summary of a `RunResult`."""
    limit = max(1, int(max_candidates))
    data = result.to_dict()
    total_cands = len(data["candidates"])
    total_seqs = len(data["sequences"])
    data["total_candidates"] = total_cands
    data["total_sequences"] = total_seqs
    data["truncated"] = bool(total_cands > limit or total_seqs > limit)
    if total_cands > limit:
        data["candidates"] = data["candidates"][:limit]
    if total_seqs > limit:
        data["sequences"] = data["sequences"][:limit]
    return data
