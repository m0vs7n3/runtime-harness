#!/usr/bin/env python3
"""Offline unit tests for runtime-harness (stdlib unittest only)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import harness as H  # noqa: E402


def synthetic_report() -> dict:
    return {
        "schema": 1,
        "harness": {
            "name": "runtime-harness", "version": H.HARNESS_VERSION, "stage": "offline",
            "started_at": "2027-01-01T00:00:00Z", "finished_at": "2027-01-01T00:00:01Z",
            "duration_s": 1.0,
        },
        "options": {
            "root": "<ROOT>", "workdir": "<WORKDIR>", "no_clone": False,
            "models": {"a_official": {"configured": True, "exists": True, "name": "m.gguf"}},
        },
        "summary": {"status": "FAIL", "PASS": 1, "FAIL": 1, "SKIP": 1, "stages": 3},
        "repos": {
            "A": {
                "name": "llama-blood-lfm3", "commit": "abc123", "branch": "main",
                "source_dirty": False, "status": "FAIL",
                "summary": {"PASS": 1, "FAIL": 1, "SKIP": 1},
                "stages": [
                    {
                        "id": "A.offline.shader_build", "title": "shaders", "stage": "offline",
                        "status": "PASS", "reason": "", "duration_s": 0.2,
                        "commands": [{"command": "bash tools/build_vulkan.sh", "command_argv": ["bash"],
                                      "exit_code": 0, "duration_s": 0.2, "timed_out": False,
                                      "locked": False, "status": "PASS"}],
                        "checks": [{"name": "exit 0", "ok": True, "detail": ""}],
                        "metrics": {"kernels": 5}, "notes": [],
                    },
                    {
                        "id": "A.gpu.parity_official", "title": "parity", "stage": "gpu",
                        "status": "FAIL", "reason": "", "duration_s": 0.5,
                        "commands": [{"command": "flock -w 10 lock python3 tests/check.py",
                                      "exit_code": 15, "duration_s": 0.5, "timed_out": False,
                                      "locked": True, "status": "FAIL"}],
                        "checks": [{"name": "gate: exact_prompts", "ok": False,
                                    "detail": "exact_prompts min 20 (got 19)"}],
                        "metrics": {"exact_prompts": 19}, "notes": [],
                    },
                    {
                        "id": "A.gpu.d1", "title": "d1", "stage": "gpu",
                        "status": "SKIP", "reason": "model not configured: a_d1", "duration_s": 0.0,
                        "commands": [], "checks": [], "metrics": {}, "notes": [],
                    },
                ],
            }
        },
    }


class GateTests(unittest.TestCase):
    def test_min_max_eq_contains_pass(self):
        rules = {
            "decode": {"min": 97.0},
            "prefill": {"min": 480.0},
            "rss_kb": {"max": 1350000},
            "status": {"eq": "ok"},
            "text": {"contains": "PASS"},
        }
        observed = {"decode": 99.69, "prefill": 485.33, "rss_kb": 1200000,
                    "status": "ok", "text": "CHAT_ORACLE PASS"}
        checks, ok = H.evaluate_gate(rules, observed)
        self.assertTrue(ok)
        self.assertEqual(len(checks), 5)
        self.assertTrue(all(c["ok"] for c in checks))

    def test_boundary_is_inclusive(self):
        checks, ok = H.evaluate_gate({"x": {"min": 43.6}, "y": {"max": 0.9}},
                                     {"x": 43.6, "y": 0.9})
        self.assertTrue(ok)
        self.assertEqual(len(checks), 2)

    def test_failure_and_missing_metric(self):
        checks, ok = H.evaluate_gate({"x": {"min": 20}, "missing": {"eq": True}},
                                     {"x": 19})
        self.assertFalse(ok)
        self.assertFalse(checks[0]["ok"])
        self.assertIn("got 19", checks[0]["detail"])
        self.assertFalse(checks[1]["ok"])
        self.assertIn("missing metric", checks[1]["detail"])

    def test_bool_strict_eq_and_type_errors(self):
        _, ok = H.evaluate_gate({"flag": {"eq": True}}, {"flag": 1})
        self.assertFalse(ok)
        _, ok = H.evaluate_gate({"flag": {"eq": True}}, {"flag": True})
        self.assertTrue(ok)
        _, ok = H.evaluate_gate({"x": {"min": 5}}, {"x": None})
        self.assertFalse(ok)
        _, ok = H.evaluate_gate({"x": {"min": 5}}, {"x": "7"})
        self.assertFalse(ok)

    def test_unknown_operator_fails(self):
        checks, ok = H.evaluate_gate({"x": {"wat": 1}}, {"x": 1})
        self.assertFalse(ok)
        self.assertIn("unknown op", checks[0]["detail"])

    def test_contains_requires_string(self):
        _, ok = H.evaluate_gate({"x": {"contains": "a"}}, {"x": ["a"]})
        self.assertFalse(ok)


class ParserTests(unittest.TestCase):
    def test_parity_parser(self):
        self.assertEqual(H.parse_parity_exact("...\nPARITY 20/20 exact\n"),
                         {"exact_prompts": 20, "total_prompts": 20})
        self.assertEqual(H.parse_parity_exact("PARITY 19/20 exact"), {"exact_prompts": 19, "total_prompts": 20})
        self.assertEqual(H.parse_parity_exact("nope"), {})

    def test_tokenizer_parser(self):
        self.assertEqual(H.parse_tokenizer_parity("Tokenizer parity: 12/12 exact matches"),
                         {"exact": 12, "total": 12})
        self.assertEqual(H.parse_tokenizer_parity("Tokenizer parity: 11/12 exact matches"),
                         {"exact": 11, "total": 12})

    def test_bench_graph_parser(self):
        text = ("decode 1 tokens at ctx=16384: 0.050 s -> 19.76 tok/s | gpu avg 47.5 ms min 47.5 max 47.5\n"
                "peak_rss_mib 7630.6\n")
        parsed = H.parse_bench_graph(text)
        self.assertAlmostEqual(parsed["decode_tok_s"], 19.76)
        self.assertAlmostEqual(parsed["rss_mib"], 7630.6)
        self.assertEqual(H.parse_bench_graph("garbage"), {})

    def test_prefill_parser(self):
        text = "prefill: 1019 tokens in 40.601s -> 25.10 tok/s\ndecode:  8 tokens in 0.297s -> 26.92 tok/s\n"
        parsed = H.parse_prefill_bench(text)
        self.assertAlmostEqual(parsed["prefill_tok_s"], 25.10)
        self.assertAlmostEqual(parsed["decode_tok_s"], 26.92)

    def test_last_json(self):
        self.assertEqual(H.parse_last_json('log\n{"a": 1}\n{"b": 2}\n'), {"b": 2})
        self.assertIsNone(H.parse_last_json("no json"))
        self.assertIsNone(H.parse_last_json(""))

    def test_mode_normalization(self):
        self.assertEqual(H.normalize_mode("0o700"), "0700")
        self.assertEqual(H.normalize_mode("600"), "0600")
        self.assertEqual(H.normalize_mode(None), "0000")


class ReportTests(unittest.TestCase):
    def test_markdown_contains_required_sections(self):
        md = H.render_markdown(synthetic_report())
        for needle in ("# runtime-harness report", "Overall: **FAIL**", "## A — llama-blood-lfm3",
                       "abc123", "`A.offline.shader_build`", "`A.gpu.parity_official`",
                       "bash tools/build_vulkan.sh", "flock -w 10 lock python3 tests/check.py",
                       "model not configured: a_d1", "gate: exact_prompts",
                       '"exact_prompts": 19', "Checks: 1/1 passed"):
            self.assertIn(needle, md)
        self.assertTrue(md.endswith("\n"))

    def test_markdown_pipe_escaping(self):
        report = synthetic_report()
        report["repos"]["A"]["stages"][2]["reason"] = "a|b\nc"
        md = H.render_markdown(report)
        self.assertIn("a\\|b c", md)

    def test_counts_and_summary(self):
        stages = [{"status": "PASS"}, {"status": "PASS"}, {"status": "SKIP"}]
        counts = H.count_statuses(stages)
        self.assertEqual(counts, {"PASS": 2, "FAIL": 0, "SKIP": 1})
        self.assertEqual(H.summarize_status(counts, 3), "PASS")
        self.assertEqual(H.summarize_status({"PASS": 0, "FAIL": 1, "SKIP": 0}, 1), "FAIL")
        self.assertEqual(H.summarize_status({"PASS": 0, "FAIL": 0, "SKIP": 0}, 0), "SKIP")

    def test_sanitize_redacts_home_and_paths(self):
        report = synthetic_report()
        fake_home = "/tmp/example-home"
        redactor = H.Redactor(home=fake_home)
        redactor.add(fake_home + "/Projects/ai", "<ROOT>")
        report["repos"]["A"]["source"] = fake_home + "/Projects/ai/llama-blood-lfm3"
        report["repos"]["A"]["stages"][0]["notes"] = ["ran in " + fake_home + "/Projects/ai"]
        json_text, md_text = H.sanitize_report(report, redactor)
        self.assertNotIn("example-home", json_text)
        self.assertNotIn("example-home", md_text)
        self.assertIn("<ROOT>/llama-blood-lfm3", json_text)
        parsed = json.loads(json_text)
        self.assertEqual(parsed["repos"]["A"]["commit"], "abc123")

    def test_defaults_do_not_hardcode_user_home(self):
        self.assertEqual(H.default_root(), ROOT_DIR.parent)
        self.assertTrue(str(H.default_workdir()).endswith("opencode/runtime-harness"))
        self.assertTrue(str(H.default_gpu_lock()).endswith("lfm3-gpu.lock"))


class StageAndCommandTests(unittest.TestCase):
    def make_harness(self, tmp: Path) -> H.Harness:
        opts = H.Options(
            stage="offline", root=tmp / "root", workdir=tmp / "work", json_path=None, md_path=None,
            no_clone=True, gpu_lock=tmp / "gpu.lock", models_dir=None, timeout=30,
            repos=["A"], require_gpu=False, blood=None, llama_tokenize=None, c_python=None,
            c_venv=None, vulkan_include=None, jobs=1, lock_wait=5, min_avail_mb=None,
            models={}, oracles={"official": None, "cyber": None},
            thresholds_path=ROOT_DIR / "thresholds.json",
        )
        opts.root.mkdir(parents=True, exist_ok=True)
        opts.models = H.resolve_models(opts)
        return H.Harness(opts, H.load_thresholds(ROOT_DIR / "thresholds.json"))

    def test_stage_classification(self):
        st = H.StageResult(id="x", title="t", stage="static")
        st.add_check("ok", True)
        self.assertEqual(st.finalize().status, "PASS")

        st = H.StageResult(id="x", title="t", stage="static")
        st.add_check("bad", False, "detail")
        self.assertEqual(st.finalize().status, "FAIL")

        st = H.StageResult(id="x", title="t", stage="static")
        st.skip("tool missing")
        self.assertEqual(st.finalize().status, "SKIP")

        st = H.StageResult(id="x", title="t", stage="static")
        st.commands.append({"status": "FAIL"})
        self.assertEqual(st.finalize().status, "FAIL")

        st = H.StageResult(id="x", title="t", stage="static")
        self.assertEqual(st.finalize().status, "SKIP")  # nothing ran and no reason

    def test_command_pass_fail_missing_and_allow_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            h = self.make_harness(Path(td))
            st = H.StageResult(id="A.t1", title="t", stage="offline")
            res = h.run(st, ["sh", "-c", "exit 0"], cwd=h.workdir)
            self.assertEqual(res.rc, 0)
            self.assertEqual(st.finalize().status, "PASS")

            st = H.StageResult(id="A.t2", title="t", stage="offline")
            res = h.run(st, ["sh", "-c", "echo boom; exit 3"], cwd=h.workdir)
            self.assertEqual(res.rc, 3)
            self.assertEqual(st.finalize().status, "FAIL")
            self.assertIn("rc=3", st.checks[-1]["detail"])

            st = H.StageResult(id="A.t3", title="t", stage="offline")
            h.run(st, ["sh", "-c", "exit 1"], cwd=h.workdir, allow_nonzero=True)
            self.assertEqual(st.finalize().status, "PASS")
            self.assertTrue(any("ignored (gated by parsed metrics)" in n for n in st.notes))

            st = H.StageResult(id="A.t4", title="t", stage="offline")
            res = h.run(st, ["definitely-not-a-real-tool-xyz"], cwd=h.workdir)
            self.assertEqual(res.rc, 127)
            self.assertEqual(st.finalize().status, "FAIL")

    def test_timeout_is_failure(self):
        with tempfile.TemporaryDirectory() as td:
            h = self.make_harness(Path(td))
            st = H.StageResult(id="A.t", title="t", stage="offline")
            res = h.run(st, ["sh", "-c", "sleep 5"], cwd=h.workdir, timeout=0.3)
            self.assertTrue(res.timed_out)
            self.assertEqual(st.finalize().status, "FAIL")

    def test_gpu_lock_command_prefix(self):
        if not shutil.which("flock"):
            self.skipTest("flock not installed")
        with tempfile.TemporaryDirectory() as td:
            h = self.make_harness(Path(td))
            st = H.StageResult(id="A.t", title="t", stage="gpu")
            res = h.run(st, ["sh", "-c", "true"], cwd=h.workdir, lock=True, timeout=10)
            self.assertEqual(res.rc, 0)
            self.assertTrue(st.commands[0]["locked"])
            self.assertIn("flock -w 5", st.commands[0]["command"])
            self.assertIn("<GPU_LOCK>", st.commands[0]["command"])
            self.assertEqual(st.finalize().status, "PASS")

    def test_forbidden_ports_and_thresholds(self):
        thresholds = H.load_thresholds(ROOT_DIR / "thresholds.json")
        self.assertEqual(set(thresholds["forbidden_ports"]), {8080, 8090})
        with tempfile.TemporaryDirectory() as td:
            o = H.Options(stage="gpu", root=Path(td), workdir=Path(td) / "w", json_path=None,
                          md_path=None, no_clone=True, gpu_lock=Path(td) / "l", models_dir=None,
                          timeout=1, repos=["A"], require_gpu=False, blood=None, llama_tokenize=None,
                          c_python=None, c_venv=None, vulkan_include=None, jobs=1, lock_wait=1,
                          min_avail_mb=None, models={}, oracles={}, thresholds_path=ROOT_DIR / "thresholds.json")
            h = H.Harness(o, thresholds)
            with self.assertRaises(ValueError):
                h._validate_port(8080)
            with self.assertRaises(ValueError):
                h._validate_port(8090)
            self.assertEqual(h._validate_port(18093), 18093)
            bad = dict(thresholds)
            bad["ports"] = dict(thresholds["ports"], A=8080)
            p = Path(td) / "t.json"
            p.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                H.load_thresholds(p)

    def test_gpu_stage_ready_skips_unconfigured_model(self):
        with tempfile.TemporaryDirectory() as td:
            h = self.make_harness(Path(td))
            h.gpu_ready["A"] = True
            st = H.StageResult(id="A.gpu.p", title="t", stage="gpu")
            self.assertFalse(h._gpu_stage_ready("A", st, ("a_official",)))
            st.skip("model not configured: a_official")
            self.assertIn("model not configured", st.reason)
            h.gpu_ready["A"] = False
            h.gpu_reason["A"] = "available memory 100 MiB < required 2048 MiB"
            st2 = H.StageResult(id="A.gpu.q", title="t", stage="gpu")
            self.assertFalse(h._gpu_stage_ready("A", st2))
            st2.skip(f"GPU preflight not passed: {h.gpu_reason['A']}")
            self.assertEqual(st2.finalize().status, "SKIP")
            self.assertIn("preflight", st2.reason)

    def test_require_gpu_turns_gpu_skip_into_fail(self):
        with tempfile.TemporaryDirectory() as td:
            h = self.make_harness(Path(td))
            h.opts.require_gpu = True
            st = H.StageResult(id="A.gpu.x", title="t", stage="gpu")
            st.skip("model not configured: a_official")
            st.finalize()
            h.stages["A"].append(st)
            report = h.finalize()
            self.assertEqual(report["repos"]["A"]["stages"][0]["status"], "FAIL")
            self.assertIn("required GPU stage skipped", report["repos"]["A"]["stages"][0]["reason"])
            self.assertEqual(report["summary"]["status"], "FAIL")


class ModelResolutionTests(unittest.TestCase):
    def test_models_dir_candidates_and_flags(self):
        with tempfile.TemporaryDirectory() as td:
            md = Path(td)
            (md / "official").mkdir()
            (md / "official/LFM3-1.7B-Q4_K_M.gguf").write_bytes(b"x")
            (md / "Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf").write_bytes(b"y")
            opts = H.Options(stage="gpu", root=Path(td), workdir=Path(td) / "w", json_path=None,
                             md_path=None, no_clone=True, gpu_lock=Path(td) / "l", models_dir=md,
                             timeout=1, repos=["A", "B"], require_gpu=False, blood=None,
                             llama_tokenize=None, c_python=None, c_venv=None, vulkan_include=None,
                             jobs=1, lock_wait=1, min_avail_mb=None, models={}, oracles={},
                             thresholds_path=ROOT_DIR / "thresholds.json")
            opts.a_official = str(md / "official/LFM3-1.7B-Q4_K_M.gguf")
            models = H.resolve_models(opts)
            self.assertEqual(models["a_official"], str(md / "official/LFM3-1.7B-Q4_K_M.gguf"))
            self.assertEqual(models["b_dory2"], str(md / "Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))
            self.assertIsNone(models["a_cyber"])


class IntegrationTests(unittest.TestCase):
    @staticmethod
    def make_fake_repo(root: Path, name: str = "llama-blood-lfm3", with_git: bool = True) -> Path:
        repo = root / name
        (repo / "tools").mkdir(parents=True)
        scan = repo / "tools" / "bullshit_scan.py"
        scan.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if '--self-test' in sys.argv:\n"
            "    print('self-test OK')\n"
            "    raise SystemExit(0)\n"
            "if '--json' in sys.argv:\n"
            "    open(sys.argv[sys.argv.index('--json') + 1], 'w').write('{}')\n"
            "if '--md' in sys.argv:\n"
            "    open(sys.argv[sys.argv.index('--md') + 1], 'w').write('# scan\\n')\n"
            "print('scan ok')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        (repo / "util.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        if with_git:
            subprocess.run(["git", "init", "-q", "-b", "main"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)
        return repo

    def test_check_stage_clean_clone_and_report(self):
        if not shutil.which("git"):
            self.skipTest("git not installed")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repos"
            root.mkdir()
            self.make_fake_repo(root)
            workdir = base / "work"
            jpath = base / "out" / "report.json"
            mpath = base / "out" / "report.md"
            rc = H.main([
                "check", "--root", str(root), "--workdir", str(workdir), "--repo", "A",
                "--json", str(jpath), "--md", str(mpath), "--timeout", "60",
            ])
            self.assertEqual(rc, 0)
            report = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["status"], "PASS")
            self.assertEqual(report["repos"]["A"]["status"], "PASS")
            self.assertEqual(report["repos"]["A"]["mode"], "clean-clone")
            self.assertTrue((workdir / "clones" / "llama-blood-lfm3" / "util.py").is_file())
            ids = [s["id"] for s in report["repos"]["A"]["stages"]]
            for wanted in ("A.setup", "A.check.scanner_self_test", "A.check.scanner_check", "A.check.py_compile"):
                self.assertIn(wanted, ids)
            md = mpath.read_text(encoding="utf-8")
            self.assertIn("runtime-harness report", md)
            self.assertIn("<ROOT>", md)
            self.assertNotIn(str(base), md)

    def test_check_stage_no_clone_leaves_source_untouched(self):
        if not shutil.which("git"):
            self.skipTest("git not installed")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repos"
            root.mkdir()
            repo = self.make_fake_repo(root)
            marker = repo / "keep-me.tmp"
            marker.write_text("untracked", encoding="utf-8")
            workdir = base / "work"
            jpath = base / "report.json"
            rc = H.main([
                "check", "--root", str(root), "--workdir", str(workdir), "--repo", "A",
                "--no-clone", "--json", str(jpath), "--md", str(base / "report.md"), "--timeout", "60",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(marker.is_file(), "no-clone mode must not clean the source repo")
            report = json.loads(jpath.read_text(encoding="utf-8"))
            self.assertEqual(report["repos"]["A"]["mode"], "no-clone")
            self.assertEqual(report["repos"]["A"]["summary"]["FAIL"], 0)

    def test_clean_clone_defaults_to_public_origin_head_and_ref_override(self):
        if not shutil.which("git"):
            self.skipTest("git not installed")
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "repos"
            root.mkdir()
            repo = self.make_fake_repo(root)
            c1 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            subprocess.run(["git", "update-ref", "refs/remotes/origin/main", c1], cwd=repo, check=True)
            subprocess.run(["git", "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main"],
                           cwd=repo, check=True)
            (repo / "util.py").write_text("def add(a, b):\n    return a + b + 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "util.py"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "ahead of public head"], cwd=repo, check=True)
            c2 = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            self.assertNotEqual(c1, c2)

            workdir = base / "work"
            j1 = base / "r1.json"
            rc = H.main(["check", "--root", str(root), "--workdir", str(workdir), "--repo", "A",
                         "--json", str(j1), "--md", str(base / "r1.md"), "--timeout", "60"])
            self.assertEqual(rc, 0)
            r1 = json.loads(j1.read_text(encoding="utf-8"))
            self.assertEqual(r1["repos"]["A"]["commit"], c1, "default should test public origin/HEAD")
            self.assertEqual(r1["repos"]["A"]["branch"], "main")

            j2 = base / "r2.json"
            rc = H.main(["check", "--root", str(root), "--workdir", str(workdir), "--repo", "A",
                         "--a-ref", "HEAD", "--json", str(j2), "--md", str(base / "r2.md"),
                         "--timeout", "60"])
            self.assertEqual(rc, 0)
            r2 = json.loads(j2.read_text(encoding="utf-8"))
            self.assertEqual(r2["repos"]["A"]["commit"], c2, "explicit --a-ref HEAD should override")

    def test_measure_helper_records_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            metrics = base / "m.json"
            out = base / "o.txt"
            err = base / "e.txt"
            rc = H.cmd_measure(["--metrics", str(metrics), "--stdout", str(out), "--stderr", str(err),
                                "--", "sh", "-c", "echo hello; echo oops >&2; exit 0"])
            self.assertEqual(rc, 0)
            data = json.loads(metrics.read_text(encoding="utf-8"))
            self.assertEqual(data["returncode"], 0)
            self.assertGreater(data["wall_s"], 0)
            self.assertIsInstance(data["peak_rss_kb"], int)
            self.assertEqual(out.read_text().strip(), "hello")
            self.assertEqual(err.read_text().strip(), "oops")
            rc = H.cmd_measure(["--metrics", str(metrics), "--stdout", str(out), "--stderr", str(err),
                                "--", "sh", "-c", "exit 7"])
            self.assertEqual(rc, 7)
            self.assertEqual(json.loads(metrics.read_text(encoding="utf-8"))["returncode"], 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
