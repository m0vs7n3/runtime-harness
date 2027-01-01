# runtime-harness report

- Harness: `runtime-harness` v1.0.0
- Stage: `offline`
- Started: `2027-01-01T07:31:10Z`
- Finished: `2027-01-01T07:32:17Z`
- Duration: 67.005 s
- Overall: **PASS** (PASS 35, FAIL 0, SKIP 0)
- Root: `<ROOT>`  Workdir: `<WORKDIR>`  No clone: False
- Models: a_cyber=unset, a_d1=unset, a_official=unset, b_dory2=unset, c_weights=unset

## Repositories

| Repo | Name | Commit | Branch | Status | PASS | FAIL | SKIP |
|---|---|---|---|---|---|---|---|
| A | llama-blood-lfm3 | `2bdf69baa64e486dec9363a19b634749461d7867` | `polish/A` | PASS | 10 | 0 | 0 |
| B | llama-blood-dory2 | `3c3417f0afc71aba6e35f6a827f799b8085ea662` | `polish/B2` | PASS | 10 | 0 | 0 |
| C | neutrino-linux | `b2842ff794f55cd1f8fb12cdd135d8f1ff81c524` | `polish/C2` | PASS | 15 | 0 | 0 |

## A — llama-blood-lfm3

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `A.setup` | static | PASS | 0.038 | commit=2bdf69baa64e486dec9363a19b634749461d7867, branch=polish/A, source_dirty=False |
| `A.check.scanner_self_test` | static | PASS | 0.15 |  |
| `A.check.scanner_check` | static | PASS | 1.631 | report_json=artifacts/20270101T073110Z/A/bullshit_scan.json, report_md=artifacts/20270101T073110Z/A/bullshit_scan.md |
| `A.check.py_compile` | static | PASS | 0.164 | files=34 |
| `A.offline.shader_build` | offline | PASS | 4.795 | kernels=65, compiler=glslangValidator |
| `A.offline.blood_check` | offline | PASS | 2.767 |  |
| `A.offline.build_bcpp` | offline | PASS | 2.313 |  |
| `A.offline.build_server` | offline | PASS | 2.682 |  |
| `A.offline.test_src` | offline | PASS | 1.556 |  |
| `A.offline.test_server` | offline | PASS | 1.471 |  |

### Stage details

#### `A.setup` — PASS (0.038 s)
Prepare clean checkout of llama-blood-lfm3
- `git -C <WORKDIR>/clones/llama-blood-lfm3 fetch --no-tags --force <ROOT>/llama-blood-lfm3 '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.013 s
- `git -C <WORKDIR>/clones/llama-blood-lfm3 checkout --force --detach 2bdf69baa64e486dec9363a19b634749461d7867` -> rc=0, 0.002 s
- `git -C <WORKDIR>/clones/llama-blood-lfm3 clean -ffdx` -> rc=0, 0.012 s
- Checks: 5/5 passed
- Metrics: `{"branch": "polish/A", "commit": "2bdf69baa64e486dec9363a19b634749461d7867", "mode": "clean-clone", "source_dirty": false}`

#### `A.check.scanner_self_test` — PASS (0.15 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.15 s
- Checks: 1/1 passed

#### `A.check.scanner_check` — PASS (1.631 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T073110Z/A/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T073110Z/A/bullshit_scan.md` -> rc=0, 1.631 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T073110Z/A/bullshit_scan.json", "report_md": "artifacts/20270101T073110Z/A/bullshit_scan.md"}`

#### `A.check.py_compile` — PASS (0.164 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile bench/bench_lfm3.py bench/modal_cuda.py bench/run_bench.py gate0/check.py gate0/make_fixtures.py tests/check_agents.py tests/check_agents_v2.py tests/check_chat.py tests/check_chat_qwen3.py tests/check_cross_backend.py tests/check_generate.py tests/check_greedy.py tests/check_kvstore.py tests/check_lfm3_chat_oracle.py tests/check_lfm3_longctx.py tests/check_lfm3_parity.py tests/check_lfm3_replay.py tests/check_lfm3_template_crosscheck.py tests/check_logits.py tests/check_memcheck.py tests/check_parity_v2.py tests/check_sampler.py tests/check_server.py tests/check_tokenizer.py tests/check_tokenizer_v2.py tests/gen_unicode.py tests/kernel_cases.py tests/kernel_cases_attn.py tests/kernel_cases_cuda.py tests/kernel_cases_v2.py tests/lfm3_common.py tests/ref_numpy.py tests/ref_tokenizer.py tools/bullshit_scan.py` -> rc=0, 0.163 s
- Checks: 1/1 passed
- Metrics: `{"files": 34}`

#### `A.offline.shader_build` — PASS (4.795 s)
Compile Vulkan compute shaders
- `bash tools/build_vulkan.sh` -> rc=0, 4.794 s
- Checks: 2/2 passed
- Metrics: `{"compiler": "glslangValidator", "kernels": 65}`

#### `A.offline.blood_check` — PASS (2.767 s)
blood check
- `<BLOOD> check` -> rc=0, 2.767 s
- Checks: 1/1 passed

#### `A.offline.build_bcpp` — PASS (2.313 s)
Build bcpp CLI
- `<BLOOD> build bcpp.main --release -o bcpp` -> rc=0, 2.312 s
- Checks: 2/2 passed

#### `A.offline.build_server` — PASS (2.682 s)
Build llama-blood-server
- `<BLOOD> build llama_blood_server.main --release -o llama-blood-server` -> rc=0, 2.682 s
- Checks: 2/2 passed

#### `A.offline.test_src` — PASS (1.556 s)
Run LFM3 and d1 Blood unit tests
- `<BLOOD> test src -k lfm3 -k d1 --release` -> rc=0, 1.556 s
- Checks: 1/1 passed

#### `A.offline.test_server` — PASS (1.471 s)
Run LFM3 server Blood tests
- `<BLOOD> test server -k LFM3 --release` -> rc=0, 1.471 s
- Checks: 1/1 passed

## B — llama-blood-dory2

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `B.setup` | static | PASS | 0.039 | commit=3c3417f0afc71aba6e35f6a827f799b8085ea662, branch=polish/B2, source_dirty=False |
| `B.check.scanner_self_test` | static | PASS | 0.159 |  |
| `B.check.scanner_check` | static | PASS | 2.457 | report_json=artifacts/20270101T073110Z/B/bullshit_scan.json, report_md=artifacts/20270101T073110Z/B/bullshit_scan.md |
| `B.check.py_compile` | static | PASS | 0.173 | files=44 |
| `B.offline.shader_build` | offline | PASS | 4.858 | kernels=69, compiler=glslangValidator |
| `B.offline.blood_check` | offline | PASS | 2.844 |  |
| `B.offline.build_bcpp` | offline | PASS | 2.321 |  |
| `B.offline.build_server` | offline | PASS | 2.46 |  |
| `B.offline.test_src` | offline | PASS | 1.426 |  |
| `B.offline.test_server` | offline | PASS | 0.376 |  |

### Stage details

#### `B.setup` — PASS (0.039 s)
Prepare clean checkout of llama-blood-dory2
- `git -C <WORKDIR>/clones/llama-blood-dory2 fetch --no-tags --force <ROOT>/llama-blood-dory2 '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.012 s
- `git -C <WORKDIR>/clones/llama-blood-dory2 checkout --force --detach 3c3417f0afc71aba6e35f6a827f799b8085ea662` -> rc=0, 0.003 s
- `git -C <WORKDIR>/clones/llama-blood-dory2 clean -ffdx` -> rc=0, 0.014 s
- Checks: 5/5 passed
- Metrics: `{"branch": "polish/B2", "commit": "3c3417f0afc71aba6e35f6a827f799b8085ea662", "mode": "clean-clone", "source_dirty": false}`

#### `B.check.scanner_self_test` — PASS (0.159 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.158 s
- Checks: 1/1 passed

#### `B.check.scanner_check` — PASS (2.457 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T073110Z/B/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T073110Z/B/bullshit_scan.md` -> rc=0, 2.457 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T073110Z/B/bullshit_scan.json", "report_md": "artifacts/20270101T073110Z/B/bullshit_scan.md"}`

#### `B.check.py_compile` — PASS (0.173 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile bench/bench_baseline.py bench/bench_lfm3.py bench/dory2_common.py bench/eval_dory2_kv.py bench/eval_dory2_m4.py bench/modal_cuda.py bench/record_dory2_oracle.py bench/run_bench.py bench/verify_dory2_parity.py bench/verify_dory2_server.py gate0/check.py gate0/make_fixtures.py tests/check_agents.py tests/check_agents_v2.py tests/check_chat.py tests/check_chat_qwen3.py tests/check_cross_backend.py tests/check_dory2_tokenizer.py tests/check_generate.py tests/check_greedy.py tests/check_kvstore.py tests/check_lfm3_chat_oracle.py tests/check_lfm3_longctx.py tests/check_lfm3_parity.py tests/check_lfm3_replay.py tests/check_lfm3_template_crosscheck.py tests/check_logits.py tests/check_memcheck.py tests/check_parity_v2.py tests/check_sampler.py tests/check_server.py tests/check_tokenizer.py tests/check_tokenizer_v2.py tests/compare_dory2_parity.py tests/gen_unicode.py tests/kernel_cases.py tests/kernel_cases_attn.py tests/kernel_cases_cuda.py tests/kernel_cases_v2.py tests/lfm3_common.py tests/ref_numpy.py tests/ref_tokenizer.py tools/bullshit_scan.py tools/inspect_dory2_gguf.py` -> rc=0, 0.172 s
- Checks: 1/1 passed
- Metrics: `{"files": 44}`

#### `B.offline.shader_build` — PASS (4.858 s)
Compile Vulkan compute shaders
- `bash tools/build_vulkan.sh` -> rc=0, 4.858 s
- Checks: 2/2 passed
- Metrics: `{"compiler": "glslangValidator", "kernels": 69}`

#### `B.offline.blood_check` — PASS (2.844 s)
blood check
- `<BLOOD> check` -> rc=0, 2.844 s
- Checks: 1/1 passed

#### `B.offline.build_bcpp` — PASS (2.321 s)
Build bcpp CLI
- `<BLOOD> build bcpp.main --release -o bcpp` -> rc=0, 2.321 s
- Checks: 2/2 passed

#### `B.offline.build_server` — PASS (2.46 s)
Build llama-blood-server
- `<BLOOD> build llama_blood_server.main --release -o llama-blood-server` -> rc=0, 2.459 s
- Checks: 2/2 passed

#### `B.offline.test_src` — PASS (1.426 s)
Run LFM3 and d1 Blood unit tests
- `<BLOOD> test src -k lfm3 -k d1 --release` -> rc=0, 1.426 s
- Checks: 1/1 passed

#### `B.offline.test_server` — PASS (0.376 s)
Run LFM3 server Blood tests
- `<BLOOD> test server -k LFM3 --release` -> rc=0, 0.376 s
- Checks: 1/1 passed

## C — neutrino-linux

| Stage | Phase | Status | Duration (s) | Reason / key metric |
|---|---|---|---|---|
| `C.setup` | static | PASS | 0.016 | commit=b2842ff794f55cd1f8fb12cdd135d8f1ff81c524, branch=polish/C2, source_dirty=False |
| `C.check.scanner_self_test` | static | PASS | 0.154 |  |
| `C.check.scanner_check` | static | PASS | 0.872 | report_json=artifacts/20270101T073110Z/C/bullshit_scan.json, report_md=artifacts/20270101T073110Z/C/bullshit_scan.md |
| `C.check.py_compile` | static | PASS | 0.177 | files=14 |
| `C.offline.python_env` | offline | PASS | 0.257 |  |
| `C.offline.cmake_configure` | offline | PASS | 0.289 | vulkan_include=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include |
| `C.offline.cmake_build` | offline | PASS | 3.141 |  |
| `C.offline.shader_validation` | offline | PASS | 3.025 |  |
| `C.offline.test_kernels` | offline | PASS | 0.002 |  |
| `C.offline.test_frontend` | offline | PASS | 0.529 |  |
| `C.offline.test_fuzz` | offline | PASS | 0.077 |  |
| `C.offline.test_security` | offline | PASS | 0.301 |  |
| `C.offline.test_harness` | offline | PASS | 3.262 | passed=6, failed=0, skipped=3 |
| `C.offline.deep_test` | offline | PASS | 16.268 |  |
| `C.offline.test_server_fast` | offline | PASS | 3.953 |  |

### Stage details

#### `C.setup` — PASS (0.016 s)
Prepare clean checkout of neutrino-linux
- `git -C <WORKDIR>/clones/neutrino-linux fetch --no-tags --force <ROOT>/neutrino-linux '+refs/heads/*:refs/remotes/harness-src/*'` -> rc=0, 0.006 s
- `git -C <WORKDIR>/clones/neutrino-linux checkout --force --detach b2842ff794f55cd1f8fb12cdd135d8f1ff81c524` -> rc=0, 0.001 s
- `git -C <WORKDIR>/clones/neutrino-linux clean -ffdx` -> rc=0, 0.002 s
- Checks: 5/5 passed
- Metrics: `{"branch": "polish/C2", "commit": "b2842ff794f55cd1f8fb12cdd135d8f1ff81c524", "mode": "clean-clone", "source_dirty": false}`

#### `C.check.scanner_self_test` — PASS (0.154 s)
bullshit_scan.py self-test
- `/usr/bin/python3 tools/bullshit_scan.py --self-test` -> rc=0, 0.154 s
- Checks: 1/1 passed

#### `C.check.scanner_check` — PASS (0.872 s)
bullshit_scan.py --check
- `/usr/bin/python3 tools/bullshit_scan.py . --check --json <WORKDIR>/artifacts/20270101T073110Z/C/bullshit_scan.json --md <WORKDIR>/artifacts/20270101T073110Z/C/bullshit_scan.md` -> rc=0, 0.872 s
- Checks: 1/1 passed
- Metrics: `{"report_json": "artifacts/20270101T073110Z/C/bullshit_scan.json", "report_md": "artifacts/20270101T073110Z/C/bullshit_scan.md"}`

#### `C.check.py_compile` — PASS (0.177 s)
py_compile tracked Python files
- `/usr/bin/python3 -m py_compile scripts/needle_test.py tests/fake_weights.py tests/parity_runner.py tests/test_deep.py tests/test_frontend.py tests/test_fuzz.py tests/test_harness.py tests/test_parity.py tests/test_security.py tests/test_server.py tests/test_support.py tools/bullshit_scan.py tools/inspect_weights.py tools/neutrino.py` -> rc=0, 0.175 s
- Checks: 1/1 passed
- Metrics: `{"files": 14}`

#### `C.offline.python_env` — PASS (0.257 s)
Resolve Python with C frontend dependencies
- Checks: 1/1 passed

#### `C.offline.cmake_configure` — PASS (0.289 s)
Configure CMake/Ninja build
- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INCLUDE_PATH=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include -DVulkan_INCLUDE_DIR=<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include` -> rc=0, 0.289 s
- Checks: 1/1 passed
- Metrics: `{"vulkan_include": "<ROOT>/llama-blood-dory2/.toolchain/vulkan-headers/usr/include"}`

#### `C.offline.cmake_build` — PASS (3.141 s)
Build C++ targets with Ninja
- `cmake --build build -j 4` -> rc=0, 3.141 s
- Checks: 4/4 passed

#### `C.offline.shader_validation` — PASS (3.025 s)
Validate GLSL shaders with spirv-val
- `sh scripts/validate_shaders.sh` -> rc=0, 3.024 s
- Checks: 1/1 passed

#### `C.offline.test_kernels` — PASS (0.002 s)
Run synthetic kernel tests
- `./build/test_kernels` -> rc=0, 0.002 s
- Checks: 1/1 passed

#### `C.offline.test_frontend` — PASS (0.529 s)
Frontend tests
- `<C_PYTHON> tests/test_frontend.py` -> rc=0, 0.529 s
- Checks: 1/1 passed

#### `C.offline.test_fuzz` — PASS (0.077 s)
Fuzz/error-handling tests
- `<C_PYTHON> tests/test_fuzz.py` -> rc=0, 0.077 s
- Checks: 1/1 passed

#### `C.offline.test_security` — PASS (0.301 s)
Security hardening tests
- `<C_PYTHON> tests/test_security.py` -> rc=0, 0.3 s
- Checks: 1/1 passed

#### `C.offline.test_harness` — PASS (3.262 s)
C test harness report
- `<C_PYTHON> tests/test_harness.py --json <WORKDIR>/artifacts/20270101T073110Z/C/test-report.json` -> rc=0, 3.26 s
- Checks: 3/3 passed
- Metrics: `{"failed": 0, "passed": 6, "skipped": 3}`

#### `C.offline.deep_test` — PASS (16.268 s)
Deep offline QA suite
- `sh scripts/deep_test.sh` -> rc=0, 16.267 s
- Checks: 1/1 passed

#### `C.offline.test_server_fast` — PASS (3.953 s)
Fast server tests (NEUTRINO_SKIP_SLOW=1, fake weights)
- `<C_PYTHON> tests/test_server.py` -> rc=0, 3.953 s
- Note: linked repo-local models/neutrino-2-mac.weights -> synthetic good.weights (no real weights)
- Checks: 1/1 passed
