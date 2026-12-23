---
name: vbio
description: Operate the vBio universal biomolecular inference, design, and serving Hub across installed arms (vprot, vdna, community vbio.arms plugins) via CLI, Python API, or MCP.
---

# vBio Agent Operating Playbook

Use `vbio` as the single typed entrypoint for biomolecular inference, folding, inverse folding, relaxation, embedding, and design across installed arms (`vprot`, `vdna`, and community `vbio.arms` plugins).

## 1. Discover Before Executing

Always inspect local hardware, installed arms, and engine readiness before launching GPU jobs:

- **CLI:** `vbio info --json`, `vbio arms --json`, `vbio engines --json`
- **MCP:** read resources `vbio://info`, `vbio://arms`, `vbio://engines`, or call `vbio_info` / `vbio_list_engines`
- **Schemas:** run `vbio schema --format mcp|gemini|openai|json` to inspect exact per-engine parameters.

## 2. Preflight With `--dry-run`

Before running a heavy GPU design campaign or multi-gigabyte weight setup:
1. Call `vbio run ... --dry-run --json` (or MCP `vbio_run` with `dry_run: true`) to validate inputs, weight paths, and resolved commands.
2. Call `vbio weights status --engine <id> --json` or `vbio weights setup --engine <id> --dry-run --json` to verify checkpoint readiness and upstream license terms.

## 3. Respect Upstream License Gates (Mandatory)

- `vbio` bundles **zero model weights**; checkpoints are downloaded directly from upstream hosts under their original authors' licenses.
- Non-commercial, source-available, custom-terms, or unrecognized licenses fail closed with exit code `3` (`code: "LICENSE_REQUIRED"`).
- **NEVER** pass `--accept-license` / `accept_license: true` automatically on behalf of a user without first presenting the upstream license name and URL from the `LICENSE_REQUIRED` error and receiving explicit user approval.

## 4. Follow the 3-Mode Execution Contract

Every engine exposes up to three modes behind one unified interface:
- **`--fast` (default):** Native GPU Tensor Core / Metal MPS / ROCm MFMA kernels + GPU graphs. Use for production inference and design throughput.
- **`--exact`:** Native strict IEEE FP32 oracle parity (`CUBLAS_PEDANTIC_MATH` / `MTLMathModeSafe`). Use to verify numerical accuracy without upstream dependency stacks.
- **`--upstream`:** Direct passthrough to the official upstream reference implementation under its own license. Use for zero-trust scientific verification or A/B auditing. Never fabricate results if `UPSTREAM_UNAVAILABLE` (exit code `4`) is returned.

## 5. Iterative Loops & Context Hygiene

- For multi-turn design/fold/relax/score loops, prefer a persistent resident server (`vbio serve --arm <arm>`) accessed via `VBioClient` or `vbio mcp --server-url http://127.0.0.1:8000` to avoid reloading weights on every call.
- Never dump raw multi-megabyte `.pdb` / `.cif` files into LLM context. Use `vbio_inspect_structure` / `vbio.inspect_structure_file(...)` to read chain IDs, residue counts, and top ranked candidates first.
