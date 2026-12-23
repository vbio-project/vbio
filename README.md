# vBio

Lightweight, pure-Python central umbrella Hub for all **vBio** in silico biomolecular inference, design, and serving engines (`vprot`, `vdna`, and future community arms such as `vchem` and `vcell`).

## Highlights

- **Zero-dependency core:** `pip install vbio-core` installs a pure-Python standard-library Hub (`import vbio`, `vbio` CLI) with zero bundled weights and zero forced GPU/C++ dependencies.
- **Modular arms via `importlib.metadata`:** Install only the biomolecular arms you need (`pip install "vbio-core[prot]"`, `pip install "vbio-core[dna]"`, or `pip install "vbio-core[all]"`). Any package declaring a `vbio.arms` entry point auto-registers with zero circular imports.
- **3-Mode Execution Contract:**
  - `--fast` *(default)*: Native C++/CUDA, Apple Silicon Metal, or AMD ROCm Tensor Core / MPS / MFMA kernels + GPU graphs + resident serving.
  - `--exact`: Native strict IEEE FP32 oracle parity (`CUBLAS_PEDANTIC_MATH` / `MTLMathModeSafe`).
  - `--upstream`: Direct passthrough to the official upstream reference implementation under its own upstream license.
- **Opt-in Weights with Explicit License Gating:** Every checkpoint displays its upstream license and URL. Non-commercial, source-available, or custom-terms weights require explicit `--accept-license` before downloading.
- **Typed Cross-Engine Bio Objects & Client:** Standardized `Sequence`, `Structure`, `Complex`, `RunResult`, and zero-dependency `VBioClient` (HTTP/1.1 + SSE, single-server or multi-arm routing).

## Installation

### From GitHub (pre-PyPI / development)

```bash
# Core pure-Python hub only (zero runtime dependencies)
pip install "git+https://github.com/vbio-project/vbio.git"

# Add modular biomolecular arms as needed (auto-discovered via `vbio.arms` entry points)
pip install "git+https://github.com/vbio-project/vprot.git"
pip install "git+https://github.com/vbio-project/vdna.git"
```

### From PyPI

PyPI distributions use the clean `vbio-*` namespace (`vbio-core`, `vbio-prot`, `vbio-dna`, `vbio-sc`) while exposing concise Python imports and CLIs (`import vbio` / `vbio`, `import vprot` / `vprot`, `import vdna` / `vdna`, `import vsc` / `vsc`):

```bash
# Core pure-Python hub only (import vbio / CLI: vbio)
pip install vbio-core

# With the protein arm (vbio-prot), genomics arm (vbio-dna), single-cell arm (vbio-sc), or all
pip install "vbio-core[prot]"
pip install "vbio-core[dna]"
pip install "vbio-core[sc]"
pip install "vbio-core[all]"
```

## CLI Quickstart

```bash
# Inspect hardware (CUDA / ROCm / Metal), installed arms, and readiness
vbio info

# List installed vbio.arms plugins and ecosystem install hints
vbio arms

# List engines across all installed arms (filterable by --arm or --modality)
vbio engines
vbio engines --arm vprot --modality antibody

# Inspect opt-in model weights & upstream licenses
vbio weights status --engine vprot-rfantibody
vbio weights setup --engine vprot-rfantibody --dry-run

# Non-permissive / custom-terms models require explicit --accept-license
vbio weights setup --engine vprot-af3 --accept-license

# Run any engine across all 3 execution modes
vbio run --engine vprot-rfantibody --out-dir out/ --target tgt.pdb --framework fw.pdb --design-loops H3:8 --fast
vbio run --engine vprot-rfantibody --out-dir out/ --target tgt.pdb --framework fw.pdb --design-loops H3:8 --exact
vbio run --engine vprot-rfantibody --out-dir out/ --target tgt.pdb --framework fw.pdb --design-loops H3:8 --upstream --dry-run

# Launch resident serving daemon for an arm
vbio serve --arm vprot --port 8000
```

## Agent-Native Usage (MCP, Tool Schemas & Playbook)

`vbio` ships a zero-dependency **Model Context Protocol (MCP)** stdio server, multi-format tool schemas, semantic exit codes (`0` OK, `2` usage, `3` license required, `4` missing resource/upstream, `5` server error), and a bundled `SKILL.md` playbook:

```bash
# Run the pure-stdlib MCP server (optionally sandboxed and/or wired to a hot `vbio serve`)
vbio mcp --allow-read-root ./inputs --allow-write-root ./runs
vbio mcp --server-url http://127.0.0.1:8000

# Export ready-to-paste MCP client config or bundled agent playbook
vbio skill --print-mcp-config
vbio skill

# Export tool & per-engine schemas for MCP, Gemini, or OpenAI function calling
vbio schema --format mcp
vbio schema --format gemini --include-serve
vbio schema --format openai --include-serve
```

## Python API

```python
import vbio

# Discover installed arms and engines
print(vbio.list_arms())
print(vbio.list_engines(arm="vprot"))

# Run with normalized typed RunResult
res = vbio.run(
    "vprot-rfantibody",
    out_dir="out/rfab",
    mode="fast",  # "fast" | "exact" | "upstream"
    target="tgt.pdb",
    framework="fw.pdb",
    design_loops="H3:8",
    dry_run=True,
)
print(res.arm, res.engine, res.mode, res.command)

# Talk to one or more resident serving daemons
with vbio.VBioClient(arms={"vprot": "http://127.0.0.1:8000"}) as client:
    print(client.health(arm="vprot"))
```

## Authoring a Community Arm (`vbio.arms`)

Arms do **not** need to depend on or import `vbio`. Simply expose a duck-typed plugin object implementing the `ArmPlugin` protocol and declare an entry point in your package's `pyproject.toml`:

```toml
[project.entry-points."vbio.arms"]
vchem = "vchem.vbio_arm:get_arm"
```

## Licensing

Original code in `vbio` is licensed under the **Apache License 2.0** (see `LICENSE` and `NOTICE`). Installed arms, upstream reference tools, and model weights remain governed solely by their original authors' licenses.
