# runtime-harness report

- Harness: `runtime-harness` v1.0.0
- Stage: `offline`
- Started: `2027-01-01T10:51:03Z`
- Finished: `2027-01-01T10:52:26Z`
- Duration: 82.256 s
- Overall: **PASS** (PASS 39, FAIL 0, SKIP 0)
- Root: `<ROOT>`  Workdir: `<WORKDIR>`  No clone: False
- Models: a_cyber=unset, a_d1=unset, a_official=unset, b_dory2=unset, c_weights=unset

## Repositories

| Repo | Name | Commit | Branch | Status | PASS | FAIL | SKIP |
|---|---|---|---|---|---|---|---|
| A | llama-blood-lfm3 | `db28ec2e3213e0b31fec8e72eb9a08f13ae1b07e` | `main` | PASS | 11 | 0 | 0 |
| B | llama-blood-dory2 | `fc69a1959b2626f4bfcf287c748b161683ed1c2e` | `main` | PASS | 13 | 0 | 0 |
| C | neutrino-linux | `3bb2ede78b6ecd51c3f9bc4d6392e72826e44987` | `master` | PASS | 15 | 0 | 0 |

## A — llama-blood-lfm3

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `A.setup` | static | PASS | 0.06 | commit=db28ec2e3213e0b31fec8e72eb9a08f13ae1b07e, branch=main, source_ref=main |
| `A.check.scanner_self_test` | static | PASS | 0.155 |  |
| `A.check.scanner_check` | static | PASS | 1.695 | report_json=artifacts/20270101T105103Z/A/bullshit_scan.json, report_md=artifacts/20270101T105103Z/A/bullshit_scan.md |
| `A.check.py_compile` | static | PASS | 0.174 | files=36 |
| `A.offline.shader_build` | offline | PASS | 5.017 | kernels=65, compiler=glslangValidator |
| `A.offline.blood_check` | offline | PASS | 3.082 |  |
| `A.offline.build_bcpp` | offline | PASS | 2.364 |  |
| `A.offline.build_server` | offline | PASS | 2.739 |  |
| `A.offline.test_src` | offline | PASS | 1.558 | picked=18, executed=18, passed=18 |
| `A.offline.test_server` | offline | PASS | 1.608 | picked=22, executed=22, passed=22 |
| `A.offline.cli_ux` | offline | PASS | 0.242 |  |

### Stage details

#### `A.setup` — PASS (0.06 s)
Prepare clean checkout of llama-blood-lfm3
- `git -C <WORKDIR>/clones/llama-blood-lfm3 fetch --no-tags --force <ROOT>/llama-blood-lfm3 '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.009 s
- `git -C <WORKDIR>/clones/llama-blood-lfm3 checkout --force --detach db28ec2e3213e0b31fec8e72eb9a08f13ae1b07e` -> rc=0, 0.021 s
- `git -C <WORKDIR>/clones/llama-blood-lfm3 clean -ffdx` -> rc=0, 0.014 s
- Checks: 5/5 passed
- Metrics: `{"branch": "main", "commit": "db28ec2e3213e0b31fec8e72eb9a08f13ae1b07e", "mode": "clean-clone", "source_dirty": false, "source_ref": "main"}`

#### `A.check.scanner_self_test` — PASS (0.155 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.154 s
- Checks: 1/1 passed

#### `A.check.scanner_check` — PASS (1.695 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T105103Z/A/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T105103Z/A/bullshit_scan.md` -> rc=0, 1.695 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T105103Z/A/bullshit_scan.json", "report_md": "artifacts/20270101T105103Z/A/bullshit_scan.md"}`

#### `A.check.py_compile` — PASS (0.174 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile bench/bench_lfm3.py bench/modal_cuda.py bench/run_bench.py gate0/check.py gate0/make_fixtures.py tests/check_agents.py tests/check_agents_v2.py tests/check_chat.py tests/check_chat_qwen3.py tests/check_cross_backend.py tests/check_generate.py tests/check_greedy.py tests/check_kvstore.py tests/check_lfm3_chat_oracle.py tests/check_lfm3_longctx.py tests/check_lfm3_parity.py tests/check_lfm3_replay.py tests/check_lfm3_splitk_boundary.py tests/check_lfm3_template_crosscheck.py tests/check_logits.py tests/check_memcheck.py tests/check_parity_v2.py tests/check_sampler.py tests/check_server.py tests/check_tokenizer.py tests/check_tokenizer_v2.py tests/check_v2_scripts.py tests/gen_unicode.py tests/kernel_cases.py tests/kernel_cases_attn.py tests/kernel_cases_cuda.py tests/kernel_cases_v2.py tests/lfm3_common.py tests/ref_numpy.py tests/ref_tokenizer.py tools/bullshit_scan.py` -> rc=0, 0.173 s
- Checks: 1/1 passed
- Metrics: `{"files": 36}`

#### `A.offline.shader_build` — PASS (5.017 s)
Compile Vulkan compute shaders
- `bash tools/build_vulkan.sh` -> rc=0, 5.016 s
- Checks: 2/2 passed
- Metrics: `{"compiler": "glslangValidator", "kernels": 65}`

#### `A.offline.blood_check` — PASS (3.082 s)
blood check
- `<BLOOD> check` -> rc=0, 3.081 s
- Checks: 1/1 passed

#### `A.offline.build_bcpp` — PASS (2.364 s)
Build bcpp CLI
- `<BLOOD> build bcpp.main --release -o bcpp` -> rc=0, 2.364 s
- Checks: 2/2 passed

#### `A.offline.build_server` — PASS (2.739 s)
Build llama-blood-server
- `<BLOOD> build llama_blood_server.main --release -o llama-blood-server` -> rc=0, 2.739 s
- Checks: 2/2 passed

#### `A.offline.test_src` — PASS (1.558 s)
Run LFM3 and d1 Blood unit tests
- `<BLOOD> test src -k lfm3 -k d1 --release` -> rc=0, 1.557 s
- Checks: 2/2 passed
- Metrics: `{"executed": 18, "failed": 0, "passed": 18, "picked": 18, "refused": 0, "skipped": 0}`

#### `A.offline.test_server` — PASS (1.608 s)
Run LFM3 server Blood tests
- `<BLOOD> test server -k LFM3 --release` -> rc=0, 1.607 s
- Checks: 2/2 passed
- Metrics: `{"executed": 22, "failed": 0, "passed": 22, "picked": 22, "refused": 0, "skipped": 0}`

#### `A.offline.cli_ux` — PASS (0.242 s)
CLI/server help, usage and exit codes (offline)
- `bash tests/check_cli_ux.sh` -> rc=0, 0.242 s
- Checks: 2/2 passed

## B — llama-blood-dory2

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `B.setup` | static | PASS | 0.067 | commit=fc69a1959b2626f4bfcf287c748b161683ed1c2e, branch=main, source_ref=main |
| `B.check.scanner_self_test` | static | PASS | 0.16 |  |
| `B.check.scanner_check` | static | PASS | 2.534 | report_json=artifacts/20270101T105103Z/B/bullshit_scan.json, report_md=artifacts/20270101T105103Z/B/bullshit_scan.md |
| `B.check.py_compile` | static | PASS | 0.181 | files=44 |
| `B.offline.shader_build` | offline | PASS | 5.32 | kernels=69, compiler=glslangValidator |
| `B.offline.blood_check` | offline | PASS | 2.933 |  |
| `B.offline.build_bcpp` | offline | PASS | 2.452 |  |
| `B.offline.build_server` | offline | PASS | 2.681 |  |
| `B.offline.test_src` | offline | PASS | 1.589 | picked=15, executed=15, passed=15 |
| `B.offline.test_dory2_kv` | offline | PASS | 1.306 | picked=5, executed=5, passed=5 |
| `B.offline.test_cli` | offline | PASS | 0.301 | picked=5, executed=5, passed=5 |
| `B.offline.test_server` | offline | PASS | 1.659 | picked=30, executed=30, passed=30 |
| `B.offline.cli_usage` | offline | PASS | 0.117 |  |

### Stage details

#### `B.setup` — PASS (0.067 s)
Prepare clean checkout of llama-blood-dory2
- `git -C <WORKDIR>/clones/llama-blood-dory2 fetch --no-tags --force <ROOT>/llama-blood-dory2 '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.018 s
- `git -C <WORKDIR>/clones/llama-blood-dory2 checkout --force --detach fc69a1959b2626f4bfcf287c748b161683ed1c2e` -> rc=0, 0.024 s
- `git -C <WORKDIR>/clones/llama-blood-dory2 clean -ffdx` -> rc=0, 0.013 s
- Checks: 5/5 passed
- Metrics: `{"branch": "main", "commit": "fc69a1959b2626f4bfcf287c748b161683ed1c2e", "mode": "clean-clone", "source_dirty": false, "source_ref": "main"}`

#### `B.check.scanner_self_test` — PASS (0.16 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.16 s
- Checks: 1/1 passed

#### `B.check.scanner_check` — PASS (2.534 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T105103Z/B/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T105103Z/B/bullshit_scan.md` -> rc=0, 2.534 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T105103Z/B/bullshit_scan.json", "report_md": "artifacts/20270101T105103Z/B/bullshit_scan.md"}`

#### `B.check.py_compile` — PASS (0.181 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile bench/bench_baseline.py bench/bench_lfm3.py bench/dory2_common.py bench/eval_dory2_kv.py bench/eval_dory2_m4.py bench/modal_cuda.py bench/record_dory2_oracle.py bench/run_bench.py bench/verify_dory2_parity.py bench/verify_dory2_server.py gate0/check.py gate0/make_fixtures.py tests/check_agents.py tests/check_agents_v2.py tests/check_chat.py tests/check_chat_qwen3.py tests/check_cross_backend.py tests/check_dory2_tokenizer.py tests/check_generate.py tests/check_greedy.py tests/check_kvstore.py tests/check_lfm3_chat_oracle.py tests/check_lfm3_longctx.py tests/check_lfm3_parity.py tests/check_lfm3_replay.py tests/check_lfm3_template_crosscheck.py tests/check_logits.py tests/check_memcheck.py tests/check_parity_v2.py tests/check_sampler.py tests/check_server.py tests/check_tokenizer.py tests/check_tokenizer_v2.py tests/compare_dory2_parity.py tests/gen_unicode.py tests/kernel_cases.py tests/kernel_cases_attn.py tests/kernel_cases_cuda.py tests/kernel_cases_v2.py tests/lfm3_common.py tests/ref_numpy.py tests/ref_tokenizer.py tools/bullshit_scan.py tools/inspect_dory2_gguf.py` -> rc=0, 0.179 s
- Checks: 1/1 passed
- Metrics: `{"files": 44}`

#### `B.offline.shader_build` — PASS (5.32 s)
Compile Vulkan compute shaders
- `bash tools/build_vulkan.sh` -> rc=0, 5.32 s
- Checks: 2/2 passed
- Metrics: `{"compiler": "glslangValidator", "kernels": 69}`

#### `B.offline.blood_check` — PASS (2.933 s)
blood check
- `<BLOOD> check` -> rc=0, 2.933 s
- Checks: 1/1 passed

#### `B.offline.build_bcpp` — PASS (2.452 s)
Build bcpp CLI
- `<BLOOD> build bcpp.main --release -o bcpp` -> rc=0, 2.451 s
- Checks: 2/2 passed

#### `B.offline.build_server` — PASS (2.681 s)
Build llama-blood-server
- `<BLOOD> build llama_blood_server.main --release -o llama-blood-server` -> rc=0, 2.681 s
- Checks: 2/2 passed

#### `B.offline.test_src` — PASS (1.589 s)
Run LFM3 and d1 Blood unit tests
- `<BLOOD> test src -k lfm3 -k d1 --release` -> rc=0, 1.589 s
- Checks: 2/2 passed
- Metrics: `{"executed": 15, "failed": 0, "passed": 15, "picked": 15, "refused": 0, "skipped": 0}`

#### `B.offline.test_dory2_kv` — PASS (1.306 s)
Run Dory2 KV cache Blood unit tests
- `<BLOOD> test src -k dory2_kv --release` -> rc=0, 1.306 s
- Checks: 2/2 passed
- Metrics: `{"executed": 5, "failed": 0, "passed": 5, "picked": 5, "refused": 0, "skipped": 0}`

#### `B.offline.test_cli` — PASS (0.301 s)
Run CLI Blood unit tests
- `<BLOOD> test src -k CLI --release` -> rc=0, 0.3 s
- Checks: 2/2 passed
- Metrics: `{"executed": 5, "failed": 0, "passed": 5, "picked": 5, "refused": 0, "skipped": 0}`

#### `B.offline.test_server` — PASS (1.659 s)
Run LFM3 server Blood tests
- `<BLOOD> test server -k LFM3 --release` -> rc=0, 1.659 s
- Checks: 2/2 passed
- Metrics: `{"executed": 30, "failed": 0, "passed": 30, "picked": 30, "refused": 0, "skipped": 0}`

#### `B.offline.cli_usage` — PASS (0.117 s)
CLI/server help, usage and exit codes (offline)
- `bash tests/check_cli_usage.sh` -> rc=0, 0.117 s
- Checks: 2/2 passed

## C — neutrino-linux

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `C.setup` | static | PASS | 0.218 | commit=3bb2ede78b6ecd51c3f9bc4d6392e72826e44987, branch=master, source_ref=master |
| `C.check.scanner_self_test` | static | PASS | 0.156 |  |
| `C.check.scanner_check` | static | PASS | 0.91 | report_json=artifacts/20270101T105103Z/C/bullshit_scan.json, report_md=artifacts/20270101T105103Z/C/bullshit_scan.md |
| `C.check.py_compile` | static | PASS | 0.184 | files=14 |
| `C.offline.python_env` | offline | PASS | 0.24 |  |
| `C.offline.cmake_configure` | offline | PASS | 0.351 | vulkan_include=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include |
| `C.offline.cmake_build` | offline | PASS | 3.066 |  |
| `C.offline.shader_validation` | offline | PASS | 3.023 |  |
| `C.offline.test_kernels` | offline | PASS | 0.002 |  |
| `C.offline.test_frontend` | offline | PASS | 2.645 |  |
| `C.offline.test_fuzz` | offline | PASS | 0.334 |  |
| `C.offline.test_security` | offline | PASS | 0.323 |  |
| `C.offline.test_harness` | offline | PASS | 9.254 | passed=6, failed=0, skipped=3 |
| `C.offline.deep_test` | offline | PASS | 17.183 |  |
| `C.offline.test_server_fast` | offline | PASS | 4.373 |  |

### Stage details

#### `C.setup` — PASS (0.218 s)
Prepare clean checkout of neutrino-linux
- `git -C <WORKDIR>/clones/neutrino-linux fetch --no-tags --force <ROOT>/neutrino-linux '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.009 s
- `git -C <WORKDIR>/clones/neutrino-linux checkout --force --detach 3bb2ede78b6ecd51c3f9bc4d6392e72826e44987` -> rc=0, 0.196 s
- `git -C <WORKDIR>/clones/neutrino-linux clean -ffdx` -> rc=0, 0.003 s
- Checks: 5/5 passed
- Metrics: `{"branch": "master", "commit": "3bb2ede78b6ecd51c3f9bc4d6392e72826e44987", "mode": "clean-clone", "source_dirty": false, "source_ref": "master"}`

#### `C.check.scanner_self_test` — PASS (0.156 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.156 s
- Checks: 1/1 passed

#### `C.check.scanner_check` — PASS (0.91 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T105103Z/C/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T105103Z/C/bullshit_scan.md` -> rc=0, 0.909 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T105103Z/C/bullshit_scan.json", "report_md": "artifacts/20270101T105103Z/C/bullshit_scan.md"}`

#### `C.check.py_compile` — PASS (0.184 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile scripts/needle_test.py tests/fake_weights.py tests/parity_runner.py tests/test_deep.py tests/test_frontend.py tests/test_fuzz.py tests/test_harness.py tests/test_parity.py tests/test_security.py tests/test_server.py tests/test_support.py tools/bullshit_scan.py tools/inspect_weights.py tools/neutrino.py` -> rc=0, 0.183 s
- Checks: 1/1 passed
- Metrics: `{"files": 14}`

#### `C.offline.python_env` — PASS (0.24 s)
Resolve Python with C frontend dependencies
- Checks: 1/1 passed

#### `C.offline.cmake_configure` — PASS (0.351 s)
Configure CMake/Ninja build
- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INCLUDE_PATH=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include -DVulkan_INCLUDE_DIR=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include` -> rc=0, 0.351 s
- Checks: 1/1 passed
- Metrics: `{"vulkan_include": "<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include"}`

#### `C.offline.cmake_build` — PASS (3.066 s)
Build C++ targets with Ninja
- `cmake --build build -j 4` -> rc=0, 3.066 s
- Checks: 4/4 passed

#### `C.offline.shader_validation` — PASS (3.023 s)
Validate GLSL shaders with spirv-val
- `sh scripts/validate_shaders.sh` -> rc=0, 3.023 s
- Checks: 1/1 passed

#### `C.offline.test_kernels` — PASS (0.002 s)
Run synthetic kernel tests
- `./build/test_kernels` -> rc=0, 0.002 s
- Checks: 1/1 passed

#### `C.offline.test_frontend` — PASS (2.645 s)
Frontend tests
- `<C_PYTHON> tests/test_frontend.py` -> rc=0, 2.645 s
- Checks: 1/1 passed

#### `C.offline.test_fuzz` — PASS (0.334 s)
Fuzz/error-handling tests
- `<C_PYTHON> tests/test_fuzz.py` -> rc=0, 0.334 s
- Checks: 1/1 passed

#### `C.offline.test_security` — PASS (0.323 s)
Security hardening tests
- `<C_PYTHON> tests/test_security.py` -> rc=0, 0.323 s
- Checks: 1/1 passed

#### `C.offline.test_harness` — PASS (9.254 s)
C test harness report
- `<C_PYTHON> tests/test_harness.py --json <WORKDIR>/artifacts/20270101T105103Z/C/test-report.json` -> rc=0, 9.252 s
- Checks: 3/3 passed
- Metrics: `{"failed": 0, "passed": 6, "skipped": 3}`

#### `C.offline.deep_test` — PASS (17.183 s)
Deep offline QA suite
- `sh scripts/deep_test.sh` -> rc=0, 17.182 s
- Checks: 1/1 passed

#### `C.offline.test_server_fast` — PASS (4.373 s)
Fast server tests (NEUTRINO_SKIP_SLOW=1, fake weights)
- `<C_PYTHON> tests/test_server.py` -> rc=0, 4.372 s
- Note: linked repo-local models/neutrino-2-mac.weights -> synthetic good.weights (no real weights)
- Checks: 1/1 passed
