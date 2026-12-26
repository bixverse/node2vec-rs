# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crate

`node2vec-rs` (lib name `node2vec_rs`, Rust 2021). node2vec (biased second-order random walks) and metapath2vec / metapath2vec++ (first-order walks constrained by a metapath over a typed graph), embedded with a skip-gram model. Library plus the `node2vec` binary in `src/main.rs`, and the Python package in `python/`.

## Common commands

```sh
cargo build --release

# CI's test invocation
cargo test --release --features flex

# Docs, as CI builds them (warnings are errors)
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --lib --features cpu,burn

# SIMD kernel bench (divan). One forced level per run on x86-64.
cargo bench --bench simd
NODE2VEC_SIMD=avx2 cargo bench --bench simd

# The binary: node2vec from an edge CSV, metapath2vec with --nodes and --metapath
cargo run --release -- --input tests/data/karate.csv --backend cpu
cargo run --release -- --input tests/data/het_edges.csv --nodes tests/data/het_nodes.csv --metapath gene-pathway-gene --backend cpu
```

The release profile sets `lto = true` and `codegen-units = 1`. Release builds are slow on purpose; do not weaken it for iteration without asking.

## Feature flags

- `cpu` (default): the Hogwild! SGD trainer in `src/cpu/`, word2vec style, no framework dependency.
- `burn`: the skip-gram model and training loop on Burn in `src/burn/`. Needs a backend on top:
  - `flex`: Burn's CPU backend.
  - `wgpu`, `metal`, `vulkan`: GPU through Burn's wgpu runtime. `metal` and `vulkan` pin the graphics API, plain `wgpu` lets the runtime pick; if several are on, the most specific wins.

The Burn backend does not implement metapath2vec; the binary rejects `--backend burn` with `--metapath`.

## Architecture

- `src/graph.rs`: `Node2VecGraph` and `compute_transition_prob`, the `(prev, curr)`-keyed transition table for the biased walks. Its memory is O(sum of deg^2).
- `src/reader.rs`: `read_graph`, edge CSV with `u32` node ids.
- `src/het/`: heterogeneous graphs. `HetGraph`, `Metapath` (parsed from specs like `gene-pathway-gene`), `WalkStats`, and `reader.rs` (`read_het_graph`), which interns string ids sorted contiguous by type, so per-type negative tables are a range and "every node of type `t`" is a range check. The walks are first-order on purpose; see the module header before touching them.
- `src/cpu/`: `train.rs` (`train_node2vec_cpu`, `CpuTrainArgs`, `NegativeTable` with a global and a per-type variant, the latter for metapath2vec++), `word2vec_model.rs` (`Word2Vec`), `matrix.rs` (the `f32` row-major embedding matrix, `to_faer` for output), `simd.rs` (the dot, SAXPY and L2-norm kernels behind the Hogwild update).
- `src/burn/`: `model.rs`, `dataset.rs`, `batch.rs`, `train.rs` (`TrainingConfig`, `train`, `sample_negatives`).
- `src/errors.rs`: `Node2VecError` (thiserror).
- `src/prelude.rs`: re-exports.

`#![warn(missing_docs)]` is on at the crate root; feature flags are documented from `Cargo.toml` through `document-features`. `#![allow(clippy::needless_range_loop)]` is deliberate: indexed loops are what the kernels want.

### SIMD

`src/cpu/simd.rs` dispatches on a `OnceLock`-cached `SimdLevel`. The 256- and 512-bit kernels are `std::arch` intrinsics behind `#[target_feature]`; only the SSE level and aarch64 use `wide`. `wide` picks its width from a compile-time cfg, so a `wide` kernel in a crate built for the x86-64 baseline silently runs as SSE whichever arm selects it. New wide kernels go in `std::arch`. `NODE2VEC_SIMD` (`scalar`, `sse`, `avx2`, `avx512`) only ever lowers the level.

## Tests

Integration tests in `tests/integration_tests.rs`, fixtures in `tests/data/` (`karate.csv`, `test_graph.csv`, `het_nodes.csv`, `het_edges.csv`). Unit tests in `#[cfg(test)]` modules inside `src/`.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3.

- `python/src/`: the PyO3 crate `node2vec-rs-py`, lib `_node2vec_rs`. It builds the core with `cpu` only, no Burn.
- `python/node2vec_rs/`: the Python package. `node2vec`, `metapath2vec` and the `Embedding` record in `_api.py`, `_node2vec_rs.pyi` stubs.
- `python/tests/`: pytest suite. `python/docs/` is the Zensical site.
- Versioned independently of the core crate, so a Python-only fix does not force a crates.io release.
- Python 3.10 or newer. Runtime dependencies are numpy and beartype.

```sh
cd python
uv sync                                    # environment, dev group included
uv run maturin develop --release           # build the extension into the venv
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv sync --group docs && uv run zensical build   # after maturin develop
```

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including dependencies in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (the Python package and others). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
