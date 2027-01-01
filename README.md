# runtime-harness

Standalone verification and benchmark harness for three Blood/Vulkan LLM runtimes.
It uses **stdlib-only Python 3** (no third-party Python packages in the harness
itself), works from clean clones by default, and never modifies the product repos.

| Key | Repository | Runtime |
|---|---|---|
| A | `llama-blood-lfm3` | Vulkan LFM3-1.7B official/Cyber + d1-2B |
| B | `llama-blood-dory2` | Vulkan Dory2 4B + inherited LFM3/d1 |
| C | `neutrino-linux` | CMake/Ninja Fermion Neutrino-2 |

## Layout

```
harness.py            CLI, checks, gates, JSON/Markdown reports (stdlib only)
thresholds.json       all numeric gates, ports and GPU preflight policy
scripts/server_e2e.py live HTTP server e2e helper (A and C)
scripts/run.sh        thin wrapper around harness.py
scripts/ci-offline.sh unit tests + offline run for CI
tests/test_harness.py offline unit/integration tests
reports/              archived offline proof run (JSON + Markdown summary)
```

## Quick start

```sh
# 1. Unit tests (offline, no repos/models needed)
python3 tests/test_harness.py

# 2. Static checks on clean clones (scanner self-test/check, py_compile)
python3 harness.py check

# 3. Default: safe offline build + CPU-only tests on clean clones
python3 harness.py offline --root /path/to/repos-parent \
  --workdir /tmp/opencode/runtime-harness \
  --json report.json --md report.md

# 4. Optional real-weight GPU gates (never run by default)
python3 harness.py gpu --models-dir /path/to/models
python3 harness.py all --require-gpu --models-dir /path/to/models
```

- `--root` defaults to the parent of the harness checkout, or `HARNESS_ROOT`.
- `--workdir` defaults to `/tmp/opencode/runtime-harness`, or `HARNESS_WORKDIR`.
- `--repo A B` restricts the run to selected repos.
- `--no-clone` runs in the source checkouts as-is; no reset, clean, or checkout is
  performed there and only gitignored build outputs are expected. Clean clones are
  the default and are reset/updated to each source repo's current `HEAD`.
- Reports are written to `--json`/`--md` (default: `WORKDIR/reports/report-STAGE.*`),
  command logs to `WORKDIR/logs/<run_id>/`. Reports redact root/workdir/home/model
  paths to `<ROOT>`, `<WORKDIR>`, `<HOME>`, `<MODEL:key>` etc.
- Exit code is `0` when no stage failed (skips are allowed) and `1` when any stage
  has a `FAIL`. `--require-gpu` converts every GPU-stage `SKIP` into a `FAIL`.

## Stages and what they check

### `check` (static, source-only)

Per repo: clean clone/update + cleanliness checks, `tools/bullshit_scan.py
--self-test`, `tools/bullshit_scan.py . --check --json --md`, and
`python3 -m py_compile` over all tracked `*.py` files (`PYTHONPYCACHEPREFIX`
points inside the workdir so no `__pycache__` lands in the repo).

### `offline` (default; `check` + CPU build/tests, no weights, no GPU)

A and B:
- `bash tools/build_vulkan.sh` (SKIP with reason if `glslangValidator`/`glslc` missing)
- `blood check` (SKIP if no `blood`; resolved from `--blood`, `BLOOD_BIN`,
  `BLOOD_TOOLCHAIN_BIN`, or `PATH`; `<bindir>/../lib` is added to `LD_LIBRARY_PATH`)
- `blood build bcpp.main --release -o bcpp`
- `blood build llama_blood_server.main --release -o llama-blood-server`
- `blood test src -k lfm3 -k d1 --release`
- `blood test server -k LFM3 --release`

C:
- Python with `numpy`, `jinja2`, `tokenizers` is resolved in this order:
  `--c-python`/`C_PY`, `--c-venv`/`C_VENV` or `WORKDIR/venv-c`, `python3` if it
  already imports them, else an external venv is created under the workdir and
  dependencies are installed (pip failure => SKIP with reason, not FAIL)
- CMake/Ninja build with `-DCMAKE_BUILD_TYPE=Release`; Vulkan headers are looked
  up via `NEUTRINO_VULKAN_INCLUDE`/`--vulkan-include`, `/usr/include`, or local
  `.toolchain/vulkan-headers/usr/include` paths; missing headers => SKIP
- `sh scripts/validate_shaders.sh` (SKIP if `glslc`/`spirv-val` missing)
- `./build/test_kernels`
- `tests/test_frontend.py`, `tests/test_fuzz.py`, `tests/test_security.py`
- `tests/test_harness.py --json ...` gated on `failed == 0` and `passed >= 6`
- `sh scripts/deep_test.sh` (with `python3` shim pointing at the resolved Python)
- `NEUTRINO_SKIP_SLOW=1 tests/test_server.py`; the suite starts the native
  engine, so offline mode generates the repo's own sparse synthetic
  `tests/fake_weights.py` file under `WORKDIR/fake-weights/` (~1 MB on disk) and
  links it at the gitignored clone path `models/neutrino-2-mac.weights`. No real
  weights or GPU are used; if an existing repo-local weights file is already
  present (`--no-clone`), it is left untouched. Missing `fake_weights.py` =>
  `SKIP`.

Missing tools produce `SKIP` with a clear reason; real failing commands or failed
gates produce `FAIL`. A failed/skipped build causes dependent stages to `SKIP`.

### `gpu` (optional; only runs with explicit `gpu` or `all`)

GPU preflight per repo: `flock` present, `pgrep` finds no foreign
`bcpp`/`llama-blood-server`/`llama-server`/`neutrino` process, and
`MemAvailable` meets the per-repo floor in `thresholds.json` (A 2048 MiB,
B 4096 MiB, C 10240 MiB; override with `--min-avail-mb`). Every GPU command is
wrapped in `flock -w <lock_wait> <gpu-lock>` so one GPU process runs at a time;
B's `c-parity` script self-locks its Vulkan children via `GPU_LOCK` instead of an
outer lock. Missing models produce `SKIP` (or `FAIL` with `--require-gpu`).

- **A**: parity 20/20 official + Cyber (oracle from `tests/oracle/` or
  `--oracle-*`/`ORACLE_*`), chat oracle, template crosscheck, replay, longctx
  4096 (RSS <= 1,600,000 kB), d1 fixtures (expected JSON, wall <= 0.9 s,
  RSS <= 1,350,000 kB, anon <= 250,000 kB, `BCPP_NO_HOST_IMPORT=1` byte equality),
  `shared_3072` benchmark (decode >= 97 tok/s, prefill >= 480 tok/s, stable tokens
  equal committed reference), Hello memory/fallback equality, live server e2e on
  port 18093.
- **B**: C kernel/KV parity (`DORY2 C PARITY PASS`), tokenizer 12/12 vs
  `llama-tokenize`, oracle manifest (exact prompts >= 56/60, tokens >= 2540/2613,
  per-config floors), server e2e on port 18091, m4 loops (1-loop >= 43.6 tok/s,
  4-loop >= 19.2 tok/s, all exact, 8-agent k1 >= 40 tok/s, k4 >= 17.5, RSS
  <= 3584 MiB), KV ablation (cosine/top1/token floors, SSD cache modes
  0700/0600, NIAH/capacity found, KV <= 740/1480 MiB at 131K/262K). Tracked
  `bench/results/*` outputs are copied to artifacts and restored byte-for-byte.
- **C**: `test_parity.py`, `test_vulkan`, `test_graph`, `bench_graph` at
  2k/16k/32k/65k/131k (decode >= 24/19.5/16.5/13.8/10.0 tok/s, RSS <= 10 GiB),
  1K bench (prefill >= 25, decode >= 26 tok/s), 8K needle exact `739184`, live
  Vulkan server e2e on port 18099.

All gates live in `thresholds.json` under `gates` plus per-repo config
(`ports`, `C.bench_graph`, `C.needle`, GPU floors). Units are explicit in key
names (`_kb`, `_mib`, `_s`, `_tok_s`).

## Model paths (GPU only; never committed, never downloaded)

Provide via flags, environment, or `--models-dir` (which searches conventional
relative names such as `LFM3-1.7B-Q4_K_M.gguf`, `cyber-lfm3-1.7b-Q4_K_M.gguf`,
`d1-2B-Q4_K_M.gguf`, `Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf`,
`neutrino-2-mac.weights` and `official/`, `lfm3-cyber/`, `d1/` subdirs).

| Model key | Flag | Environment |
|---|---|---|
| A official | `--a-official` | `A_MODEL_OFFICIAL` |
| A Cyber | `--a-cyber` | `A_MODEL_CYBER` |
| A d1 | `--a-d1` | `A_MODEL_D1` |
| B Dory2 | `--b-model` | `B_MODEL` or `DORY2_MODEL` |
| C Neutrino-2 | `--c-weights` | `C_MODEL` or `NEUTRINO_WEIGHTS` |
| B tokenizer ref | `--llama-tokenize` | `LLAMA_TOKENIZE` |
| A oracles | `--oracle-official`, `--oracle-cyber` | `ORACLE_OFFICIAL`, `ORACLE_CYBER` |
| Models directory | `--models-dir` | `MODELS_DIR` or `HARNESS_MODELS_DIR` |

Other overrides: `--blood`/`BLOOD_BIN`, `--c-python`/`C_PY`, `--c-venv`/`C_VENV`,
`--vulkan-include`/`NEUTRINO_VULKAN_INCLUDE`, `--gpu-lock`/`GPU_LOCK`,
`--timeout`/`HARNESS_TIMEOUT`, `--jobs`/`HARNESS_JOBS`, `--min-avail-mb`.

## Safety rules

- Offline mode runs no model weights, no GPU and no server ports.
- GPU mode is opt-in (`gpu`/`all`), holds one `flock` per GPU command, and checks
  `pgrep` for foreign GPU processes plus available memory before starting.
- Ports 8080 and 8090 are forbidden; harness servers use 18091-18099 only, and
  `thresholds.json` / `server_e2e.py` / `harness.py` reject forbidden ports.
- Weights are read-only external inputs referenced by env/flag/symlink; nothing
  under `WORKDIR` is committed and product repos are never pushed or edited.
- `--no-clone` never resets/cleans source checkouts; clone mode resets the
  dedicated `WORKDIR/clones/<repo>` copies to the source `HEAD`.

## CI / offline mode

Use `scripts/ci-offline.sh` (runs unit tests, then `harness.py offline` with JSON
and Markdown reports under the workdir). To keep CI hermetic, set `--root`,
`--workdir`, `--c-python`/`C_PY`, and `--blood`/`BLOOD_BIN` explicitly and leave
model flags unset; tools that are absent become `SKIP` entries in the report.
For a static-only gate use `python3 harness.py check`. To prove the GPU stage is
wired without a GPU, `python3 harness.py gpu --json ... --md ...` produces
explicit `SKIP` reasons (low memory/foreign process/unset model) and exits 0
unless `--require-gpu` is passed.
