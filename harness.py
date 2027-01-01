#!/usr/bin/env python3
"""Standalone verification/benchmark harness for three Blood/Vulkan LLM runtimes.

Repos:
  A  llama-blood-lfm3   (Vulkan LFM3-1.7B official/Cyber + d1-2B)
  B  llama-blood-dory2  (Vulkan Dory2 4B + inherited LFM3/d1)
  C  neutrino-linux     (CMake/Ninja Fermion Neutrino-2)

Stages:
  check    static, source-only checks on clean clones
  offline  check + builds and CPU-only tests (default; no weights, no GPU)
  gpu      optional real-weight GPU gates under one shared flock (env/flags only)
  all      offline + gpu

Stdlib only. No third-party Python dependencies.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

HARNESS_VERSION = "1.0.0"
HERE = Path(__file__).resolve().parent
DEFAULT_THRESHOLDS = HERE / "thresholds.json"
SERVER_E2E = HERE / "scripts" / "server_e2e.py"

REPOS = {
    "A": {"name": "llama-blood-lfm3", "title": "llama-blood-lfm3 (Vulkan LFM3 + d1)"},
    "B": {"name": "llama-blood-dory2", "title": "llama-blood-dory2 (Vulkan Dory2 4B + LFM3/d1)"},
    "C": {"name": "neutrino-linux", "title": "neutrino-linux (CMake/Ninja Neutrino-2)"},
}
REPO_KEYS = tuple(REPOS)

MODEL_SPECS = {
    "a_official": {
        "env": ["A_MODEL_OFFICIAL"], "flag": "a_official",
        "candidates": ["official/LFM3-1.7B-Q4_K_M.gguf", "LFM3-1.7B-Q4_K_M.gguf"],
    },
    "a_cyber": {
        "env": ["A_MODEL_CYBER"], "flag": "a_cyber",
        "candidates": ["lfm3-cyber/cyber-lfm3-1.7b-Q4_K_M.gguf", "cyber-lfm3-1.7b-Q4_K_M.gguf"],
    },
    "a_d1": {
        "env": ["A_MODEL_D1"], "flag": "a_d1",
        "candidates": ["d1/d1-2B-Q4_K_M.gguf", "d1-2B-Q4_K_M.gguf"],
    },
    "b_dory2": {
        "env": ["B_MODEL", "DORY2_MODEL"], "flag": "b_model",
        "candidates": ["Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf", "dory2/Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"],
    },
    "c_weights": {
        "env": ["C_MODEL", "NEUTRINO_WEIGHTS"], "flag": "c_weights",
        "candidates": ["neutrino-2-mac.weights"],
    },
}

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
_MISSING = object()


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tail_text(text: str, limit: int = 2000) -> str:
    if not text:
        return ""
    text = text[-limit:]
    return text


def join_cmd(argv) -> str:
    try:
        return shlex.join([str(a) for a in argv])
    except AttributeError:  # pragma: no cover - very old Python
        return " ".join(str(a) for a in argv)


class Redactor:
    """Replace machine-specific paths with stable tokens in reports."""

    def __init__(self, home: str | None = None):
        self.pairs: list[tuple[str, str]] = []
        if home:
            self.add(home, "<HOME>")

    def add(self, path, token: str) -> None:
        if not path:
            return
        p = str(path)
        if p and all(existing != p for existing, _ in self.pairs):
            self.pairs.append((p, token))

    def apply(self, text) -> str:
        if text is None:
            return ""
        s = str(text)
        for p, token in sorted(self.pairs, key=lambda item: -len(item[0])):
            s = s.replace(p, token)
        return s


@dataclass
class ProcessResult:
    rc: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False


def run_process(argv, cwd=None, env=None, timeout: float = 1800) -> ProcessResult:
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            [str(a) for a in argv], cwd=cwd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, errors="replace", start_new_session=True,
        )
    except FileNotFoundError:
        return ProcessResult(127, "", f"command not found: {argv[0]}", round(time.monotonic() - t0, 3))
    except OSError as exc:
        return ProcessResult(126, "", str(exc), round(time.monotonic() - t0, 3))
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            out, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
        err = (err or "") + f"\n[timeout after {timeout}s]"
    rc = proc.returncode if proc.returncode is not None else -9
    return ProcessResult(rc, out or "", err or "", round(time.monotonic() - t0, 3), timed_out)


@dataclass
class StageResult:
    id: str
    title: str
    stage: str
    repo: str = ""
    status: str = ""
    reason: str = ""
    commands: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)
    duration_s: float = 0.0
    _started: float = field(default_factory=time.monotonic, repr=False)

    def add_check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.checks.append({"name": str(name), "ok": ok, "detail": str(detail)})
        return ok

    def note(self, text: str) -> None:
        self.notes.append(str(text))

    def skip(self, reason: str) -> None:
        if not self.status:
            self.status = SKIP
            self.reason = str(reason)

    def finalize(self) -> "StageResult":
        if not self.status:
            failed_cmd = any(c.get("status") == FAIL for c in self.commands)
            failed_check = any(not c.get("ok") for c in self.checks)
            if not self.commands and not self.checks:
                self.status = SKIP
            else:
                self.status = FAIL if (failed_cmd or failed_check) else PASS
        self.duration_s = round(time.monotonic() - self._started, 3)
        return self

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "stage": self.stage,
            "status": self.status,
            "reason": self.reason,
            "duration_s": self.duration_s,
            "commands": self.commands,
            "checks": self.checks,
            "metrics": self.metrics,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Threshold checking (pure functions, unit tested)
# ---------------------------------------------------------------------------

def evaluate_gate(rules: dict, observed: dict) -> tuple[list[dict], bool]:
    """Evaluate {metric: {min|max|eq|ne|contains: target}} rules against observed metrics."""
    checks: list[dict] = []
    for key, cond in rules.items():
        val = observed.get(key, _MISSING)
        ok = False
        detail = ""
        if val is _MISSING:
            detail = f"missing metric {key}"
        elif not isinstance(cond, dict) or not cond:
            detail = f"invalid rule for {key}"
        else:
            parts = []
            ok = True
            for op, target in cond.items():
                if op == "min":
                    passed = isinstance(val, (int, float)) and not isinstance(val, bool) and val >= target
                elif op == "max":
                    passed = isinstance(val, (int, float)) and not isinstance(val, bool) and val <= target
                elif op == "eq":
                    passed = (val == target) and (isinstance(val, bool) == isinstance(target, bool))
                elif op == "ne":
                    passed = val != target
                elif op == "contains":
                    passed = isinstance(val, str) and str(target) in val
                else:
                    passed = False
                    parts.append(f"{key}: unknown op {op!r}")
                    ok = False
                    continue
                parts.append(f"{key} {op} {target!r} (got {val!r}): {'ok' if passed else 'FAIL'}")
                ok = ok and passed
            detail = "; ".join(parts)
        checks.append({"name": f"gate: {key}", "ok": bool(ok), "detail": detail})
    return checks, bool(checks) and all(c["ok"] for c in checks)


def parse_parity_exact(text: str) -> dict:
    m = re.search(r"PARITY\s+(\d+)/(\d+)\s+exact", text)
    if not m:
        return {}
    return {"exact_prompts": int(m.group(1)), "total_prompts": int(m.group(2))}


def parse_tokenizer_parity(text: str) -> dict:
    m = re.search(r"Tokenizer parity:\s+(\d+)/(\d+)\s+exact matches", text)
    if not m:
        return {}
    return {"exact": int(m.group(1)), "total": int(m.group(2))}


def parse_bench_graph(text: str) -> dict:
    out: dict = {}
    m = re.search(r"decode\s+\d+\s+tokens at ctx=\d+:.*?->\s*([\d.]+)\s+tok/s", text)
    if m:
        out["decode_tok_s"] = float(m.group(1))
    m = re.search(r"peak_rss_mib\s+([\d.]+)", text)
    if m:
        out["rss_mib"] = float(m.group(1))
    return out


def parse_prefill_bench(text: str) -> dict:
    out: dict = {}
    m = re.search(r"prefill:\s+\d+\s+tokens in [\d.]+s -> ([\d.]+) tok/s", text)
    if m:
        out["prefill_tok_s"] = float(m.group(1))
    m = re.search(r"decode:\s+\d+\s+tokens in [\d.]+s -> ([\d.]+) tok/s", text)
    if m:
        out["decode_tok_s"] = float(m.group(1))
    return out


def parse_last_json(text: str):
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def normalize_mode(mode: str) -> str:
    s = str(mode or "").strip()
    if s.startswith("0o"):
        s = s[2:]
    return s.zfill(4)


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def count_statuses(stages: list[dict]) -> dict:
    counts = {PASS: 0, FAIL: 0, SKIP: 0}
    for st in stages:
        status = st.get("status")
        if status in counts:
            counts[status] += 1
    return counts


def summarize_status(counts: dict, total: int) -> str:
    if counts.get(FAIL, 0) > 0:
        return FAIL
    if total == 0:
        return SKIP
    return PASS


def render_markdown(report: dict) -> str:
    lines: list[str] = []
    has_meta = report.get("harness", {})
    summary = report.get("summary", {})
    lines.append("# runtime-harness report")
    lines.append("")
    lines.append(f"- Harness: `{has_meta.get('name', 'runtime-harness')}` v{has_meta.get('version', '')}")
    lines.append(f"- Stage: `{has_meta.get('stage', '')}`")
    lines.append(f"- Started: `{has_meta.get('started_at', '')}`")
    lines.append(f"- Finished: `{has_meta.get('finished_at', '')}`")
    lines.append(f"- Duration: {has_meta.get('duration_s', 0)} s")
    lines.append(
        f"- Overall: **{summary.get('status', '')}** "
        f"(PASS {summary.get(PASS, 0)}, FAIL {summary.get(FAIL, 0)}, SKIP {summary.get(SKIP, 0)})"
    )
    opts = report.get("options", {})
    if opts:
        lines.append(f"- Root: `{opts.get('root', '')}`  Workdir: `{opts.get('workdir', '')}`  "
                     f"No clone: {opts.get('no_clone', False)}")
    if opts.get("models"):
        mods = ", ".join(
            f"{k}={'ok' if v.get('exists') else ('missing' if v.get('configured') else 'unset')}"
            for k, v in sorted(opts["models"].items())
        )
        lines.append(f"- Models: {mods}")
    lines.append("")
    lines.append("## Repositories")
    lines.append("")
    lines.append("| Repo | Name | Commit | Branch | Status | PASS | FAIL | SKIP |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for key, repo in report.get("repos", {}).items():
        s = repo.get("summary", {})
        lines.append(
            f"| {key} | {repo.get('name', '')} | `{repo.get('commit', '') or '-'}` | "
            f"`{repo.get('branch', '') or '-'}` | {repo.get('status', '')} | "
            f"{s.get(PASS, 0)} | {s.get(FAIL, 0)} | {s.get(SKIP, 0)} |"
        )
    lines.append("")
    for key, repo in report.get("repos", {}).items():
        lines.append(f"## {key} — {repo.get('name', '')}")
        lines.append("")
        if repo.get("source_dirty"):
            lines.append(f"> Source checkout had uncommitted changes; tests ran on committed `{repo.get('commit', '')}`.")
            lines.append("")
        lines.append("| Stage | Phase | Status | Duration (s) | Reason / key metric |")
        lines.append("|---|---|---|---|---|")
        for st in repo.get("stages", []):
            reason = st.get("reason") or ""
            if not reason and st.get("metrics"):
                reason = ", ".join(f"{k}={v}" for k, v in list(st["metrics"].items())[:3])
            reason = str(reason).replace("|", "\\|").replace("\n", " ")[:160]
            lines.append(
                f"| `{st.get('id', '')}` | {st.get('stage', '')} | {st.get('status', '')} | "
                f"{st.get('duration_s', 0)} | {reason} |"
            )
        lines.append("")
        lines.append("### Stage details")
        for st in repo.get("stages", []):
            lines.append("")
            lines.append(f"#### `{st.get('id', '')}` — {st.get('status', '')} ({st.get('duration_s', 0)} s)")
            if st.get("title"):
                lines.append(f"{st['title']}")
            if st.get("reason"):
                lines.append(f"- Reason: {st['reason']}")
            for cmd in st.get("commands", []):
                lock = " [flock]" if cmd.get("locked") else ""
                rc = cmd.get("exit_code")
                tm = " [timeout]" if cmd.get("timed_out") else ""
                lines.append(f"- `{cmd.get('command', '')}` -> rc={rc}, {cmd.get('duration_s', 0)} s{lock}{tm}")
            for note in st.get("notes", []):
                lines.append(f"- Note: {note}")
            for chk in st.get("checks", []):
                if not chk.get("ok") or st.get("status") != PASS:
                    mark = "ok" if chk.get("ok") else "FAIL"
                    lines.append(f"- check [{mark}] {chk.get('name', '')}: {chk.get('detail', '')}")
            if st.get("checks") and all(c.get("ok") for c in st["checks"]) and st.get("status") == PASS:
                lines.append(f"- Checks: {len(st['checks'])}/{len(st['checks'])} passed")
            if st.get("metrics"):
                lines.append(f"- Metrics: `{json.dumps(st['metrics'], sort_keys=True)}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Options and model resolution
# ---------------------------------------------------------------------------

@dataclass
class Options:
    stage: str
    root: Path
    workdir: Path
    json_path: Path | None
    md_path: Path | None
    no_clone: bool
    gpu_lock: Path
    models_dir: Path | None
    timeout: int
    repos: list[str]
    require_gpu: bool
    blood: str | None
    llama_tokenize: str | None
    c_python: str | None
    c_venv: Path | None
    vulkan_include: str | None
    jobs: int
    lock_wait: int
    min_avail_mb: int | None
    models: dict
    oracles: dict
    thresholds_path: Path
    repo_sources: dict = field(default_factory=dict)
    repo_refs: dict = field(default_factory=dict)
    fetch_source: bool = False


def default_workdir() -> Path:
    return Path(tempfile.gettempdir()) / "opencode" / "runtime-harness"


def default_root() -> Path:
    return Path(os.environ.get("HARNESS_ROOT") or HERE.parent)


def default_gpu_lock() -> Path:
    return Path(os.environ.get("GPU_LOCK") or (Path(tempfile.gettempdir()) / "opencode" / "lfm3-gpu.lock"))


def load_thresholds(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    forbidden = set(data.get("forbidden_ports", [8080, 8090]))
    ports = data.get("ports", {})
    for name, port in ports.items():
        if port in forbidden:
            raise ValueError(f"thresholds port {name}={port} is forbidden")
    return data


def resolve_models(opts: Options) -> dict:
    models: dict = {}
    for key, spec in MODEL_SPECS.items():
        flag_val = getattr(opts, spec["flag"], None)
        env_val = next((os.environ[e] for e in spec["env"] if os.environ.get(e)), None)
        path = flag_val or env_val
        if path:
            models[key] = os.path.expanduser(str(path))
            continue
        found = None
        if opts.models_dir:
            for rel in spec["candidates"]:
                cand = Path(opts.models_dir) / rel
                if cand.is_file():
                    found = str(cand)
                    break
        models[key] = found
    for key in ("official", "cyber"):
        val = opts.oracles.get(key) or os.environ.get(f"ORACLE_{key.upper()}")
        opts.oracles[key] = os.path.expanduser(str(val)) if val else None
    return models


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------

class Harness:
    def __init__(self, opts: Options, thresholds: dict):
        self.opts = opts
        self.thresholds = thresholds
        self.root = Path(opts.root)
        self.workdir = Path(opts.workdir)
        self.gpu_lock = Path(opts.gpu_lock)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        self.logs_dir = self.workdir / "logs" / self.run_id
        self.artifacts_dir = self.workdir / "artifacts" / self.run_id
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        self.redactor = Redactor(home=str(Path.home()))
        self.redactor.add(self.root, "<ROOT>")
        self.redactor.add(self.workdir, "<WORKDIR>")
        self.redactor.add(self.gpu_lock, "<GPU_LOCK>")
        for key, path in opts.models.items():
            if path:
                self.redactor.add(path, f"<MODEL:{key}>")
        for key, path in opts.oracles.items():
            if path:
                self.redactor.add(path, f"<ORACLE:{key}>")
        if opts.c_python:
            self.redactor.add(opts.c_python, "<C_PYTHON>")
        if opts.c_venv:
            self.redactor.add(str(opts.c_venv), "<C_VENV>")
        if opts.llama_tokenize:
            self.redactor.add(opts.llama_tokenize, "<LLAMA_TOKENIZE>")

        self._started = time.monotonic()
        self.started_iso = utc_now()
        self.stages: dict[str, list[StageResult]] = {key: [] for key in REPO_KEYS}
        self.repo_dirs: dict[str, Path | None] = {key: None for key in REPO_KEYS}
        self.repo_meta: dict[str, dict] = {}
        self.models = opts.models
        self.oracles = dict(opts.oracles)
        self._ab_bins: dict[str, tuple[bool, str]] = {}
        self._pkg_fetched: dict[str, bool] = {}
        self._c_build_ok: bool | None = None
        self._c_py_initialized = False
        self.c_python: str | None = None
        self.gpu_ready: dict[str, bool] = {}
        self.gpu_reason: dict[str, str] = {}
        self.lock_wait = int(opts.lock_wait)

        self.base_env = os.environ.copy()
        self.base_env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.base_env["PYTHONPYCACHEPREFIX"] = str(self.workdir / "pycache")
        self.python = shutil.which("python3", path=self.base_env.get("PATH", os.defpath)) or sys.executable
        self.blood_path = self._resolve_blood()
        if self.blood_path:
            self.redactor.add(self.blood_path, "<BLOOD>")

    # -- environment / tools ------------------------------------------------
    def _resolve_blood(self) -> str | None:
        cand = self.opts.blood or os.environ.get("BLOOD_BIN")
        if not cand and os.environ.get("BLOOD_TOOLCHAIN_BIN"):
            cand = str(Path(os.environ["BLOOD_TOOLCHAIN_BIN"]) / "blood")
        if not cand:
            cand = shutil.which("blood", path=self.base_env.get("PATH", os.defpath))
        if not cand:
            return None
        p = Path(cand).expanduser()
        if not (p.is_file() and os.access(p, os.X_OK)):
            return None
        bindir = str(p.parent)
        self.base_env["PATH"] = bindir + os.pathsep + self.base_env.get("PATH", "")
        libdir = os.environ.get("BLOOD_LIB_DIR") or str(p.parent.parent / "lib")
        if Path(libdir).is_dir():
            existing = self.base_env.get("LD_LIBRARY_PATH", "")
            parts = [x for x in existing.split(os.pathsep) if x]
            if libdir not in parts:
                self.base_env["LD_LIBRARY_PATH"] = os.pathsep.join([libdir] + parts)
        return str(p)

    def have_tool(self, name: str) -> str | None:
        return shutil.which(name, path=self.base_env.get("PATH", os.defpath))

    def rules(self, name: str) -> dict:
        return self.thresholds["gates"][name]

    def port(self, name: str) -> int:
        return int(self.thresholds["ports"][name])

    def _validate_port(self, port: int) -> int:
        forbidden = set(self.thresholds.get("forbidden_ports", [8080, 8090]))
        if port in forbidden:
            raise ValueError(f"refusing forbidden port {port} (never use 8080/8090)")
        if port not in range(18091, 18100):
            raise ValueError(f"port {port} outside reserved 18091-18099 range")
        return port

    def new_stage(self, repo: str, sid: str, title: str, stage: str) -> StageResult:
        st = StageResult(id=sid, title=title, stage=stage, repo=repo)
        self.stages[repo].append(st)
        return st

    def log_append(self, stage: StageResult, text: str) -> None:
        try:
            path = self.logs_dir / f"{stage.id}.log"
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(text)
                if not text.endswith("\n"):
                    fh.write("\n")
        except OSError:
            pass

    def run(self, stage: StageResult, argv, cwd, env_extra: dict | None = None,
            timeout: float | None = None, lock: bool = False, allow_nonzero: bool = False,
            show_output: bool = False) -> ProcessResult:
        cwd = Path(cwd)
        full_argv = [str(a) for a in argv]
        actual_argv = list(full_argv)
        if lock:
            self.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
            actual_argv = ["flock", "-w", str(self.lock_wait), str(self.gpu_lock)] + actual_argv
        env = self.base_env.copy()
        if env_extra:
            env.update({str(k): str(v) for k, v in env_extra.items()})
        timeout_eff = float(timeout if timeout is not None else self.opts.timeout)
        res = run_process(actual_argv, cwd=cwd, env=env, timeout=timeout_eff)
        status = PASS if (res.rc == 0 or allow_nonzero) and not res.timed_out else FAIL
        command_text = self.redactor.apply(join_cmd(full_argv))
        if lock:
            command_text = self.redactor.apply(
                f"flock -w {self.lock_wait} {self.gpu_lock} {join_cmd(full_argv)}"
            )
        rec = {
            "command": command_text,
            "cwd": self.redactor.apply(str(cwd)),
            "exit_code": res.rc,
            "duration_s": res.duration_s,
            "timed_out": res.timed_out,
            "locked": bool(lock),
            "status": status,
            "stdout_tail": self.redactor.apply(tail_text(res.stdout)),
            "stderr_tail": self.redactor.apply(tail_text(res.stderr)),
        }
        stage.commands.append(rec)
        self.log_append(
            stage,
            f"$ {command_text}\n[cwd={self.redactor.apply(str(cwd))} rc={res.rc} duration={res.duration_s}s "
            f"timeout={res.timed_out} locked={lock}]\n--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}\n",
        )
        if not allow_nonzero:
            stage.add_check(
                f"command exit 0: {self.redactor.apply(join_cmd(full_argv[:3]))}",
                res.rc == 0 and not res.timed_out,
                f"rc={res.rc}" + (f", timed out after {timeout_eff}s" if res.timed_out else ""),
            )
        elif res.timed_out:
            stage.add_check(f"command did not time out: {self.redactor.apply(join_cmd(full_argv[:3]))}",
                            False, f"timed out after {timeout_eff}s")
            stage.note("exit code ignored (gated by parsed metrics); timeout is a failure")
        elif res.rc != 0:
            stage.note(f"exit code {res.rc} ignored (gated by parsed metrics)")
        if show_output and res.stdout:
            stage.note("output: " + self.redactor.apply(tail_text(res.stdout, 400)))
        return res

    def _executable(self, path: Path) -> bool:
        return path.is_file() and os.access(path, os.X_OK)

    # -- git helpers --------------------------------------------------------
    def git_text(self, argv: list[str], cwd: Path) -> str | None:
        res = run_process(["git"] + argv, cwd=cwd, env=self.base_env, timeout=120)
        return res.stdout.strip() if res.rc == 0 else None

    # -- setup --------------------------------------------------------------
    def _resolve_source_ref(self, src: Path, key: str) -> tuple[str | None, str]:
        """Resolve the commit to test and a human-readable ref name.

        Clean-clone mode defaults to the source repo's public default-branch head
        (origin/HEAD if present, else HEAD); --*-ref overrides with any commit/ref.
        """
        if self.opts.no_clone:
            return self.git_text(["rev-parse", "HEAD"], src), "HEAD"
        explicit = self.opts.repo_refs.get(key)
        if explicit:
            ref = explicit
        else:
            sym = self.git_text(["symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD"], src)
            ref = sym or "HEAD"
        sha = self.git_text(["rev-parse", "--verify", f"{ref}^{{commit}}"], src)
        if not sha and ref.startswith("origin/"):
            sha = self.git_text(["rev-parse", "--verify", f"refs/remotes/{ref}^{{commit}}"], src)
        label = ref
        for prefix in ("refs/remotes/origin/", "remotes/origin/", "origin/"):
            if label.startswith(prefix):
                label = label[len(prefix):]
                break
        if ref == "HEAD":
            label = self.git_text(["rev-parse", "--abbrev-ref", "HEAD"], src) or "HEAD"
        return sha, label

    def prepare_repo(self, key: str) -> StageResult:
        name = REPOS[key]["name"]
        st = self.new_stage(key, f"{key}.setup", f"Prepare clean checkout of {name}", "static")
        src_override = self.opts.repo_sources.get(key)
        src = Path(src_override).expanduser() if src_override else (self.root / name)
        if src_override:
            self.redactor.add(str(src), f"<REPO:{key}>")
        if not src.is_dir():
            st.add_check("source repository exists", False, str(src.name))
            st.finalize()
            self.repo_dirs[key] = None
            return st
        if not self.have_tool("git"):
            st.skip("git not found in PATH")
            st.finalize()
            self.repo_dirs[key] = None
            return st
        dirty = self.git_text(["status", "--porcelain"], src) or ""
        if self.opts.fetch_source and not self.opts.no_clone:
            self.run(st, ["git", "-C", str(src), "fetch", "--prune", "origin"], cwd=src, allow_nonzero=True)
        if self.opts.no_clone:
            head = self.git_text(["rev-parse", "HEAD"], src)
            branch = self.git_text(["rev-parse", "--abbrev-ref", "HEAD"], src) or "HEAD"
            ref = branch
        else:
            head, ref = self._resolve_source_ref(src, key)
            branch = ref
        if not head:
            st.add_check("source ref resolved", False, f"could not resolve ref {ref!r}")
            st.finalize()
            self.repo_dirs[key] = None
            return st

        if self.opts.no_clone:
            repo_dir = src
            st.note("no-clone mode: using source checkout as-is (no reset/clean; only gitignored build outputs expected)")
            st.add_check("git HEAD resolved", True, head[:12])
        else:
            clone = self.workdir / "clones" / name
            clone.parent.mkdir(parents=True, exist_ok=True)
            if not (clone / ".git").exists():
                if clone.exists():
                    shutil.rmtree(clone)
                self.run(st, ["git", "clone", "--no-hardlinks", "--no-checkout", str(src), str(clone)],
                         cwd=self.workdir, timeout=max(self.opts.timeout, 600))
            self.run(
                st,
                ["git", "-C", str(clone), "fetch", "--no-tags", "--force", str(src),
                 "+refs/heads/*:refs/remotes/harness-src/*"],
                cwd=self.workdir, allow_nonzero=True,
            )
            if self.git_text(["cat-file", "-e", f"{head}^{{commit}}"], clone) is None:
                self.run(st, ["git", "-C", str(clone), "fetch", "--no-tags", str(src), head],
                         cwd=self.workdir, allow_nonzero=True)
            self.run(st, ["git", "-C", str(clone), "checkout", "--force", "--detach", head], cwd=self.workdir)
            self.run(st, ["git", "-C", str(clone), "clean", "-ffdx"], cwd=self.workdir)
            got = self.git_text(["rev-parse", "HEAD"], clone)
            st.add_check("clone is at target commit", got == head, f"clone={got} target={head}")
            dirt = self.git_text(["status", "--porcelain"], clone) or ""
            st.add_check("clone clean after reset", dirt == "", dirt[:200])
            leaked = [x for x in (".blood", ".toolchain", ".venv", "HANDOFF", "HANDOFF.md", "verify-output", ".tmp")
                      if (clone / x).exists()]
            st.add_check("no local-artifact paths in clean clone", not leaked, ", ".join(leaked))
            repo_dir = clone

        self.repo_dirs[key] = repo_dir
        main_repo = repo_dir
        self.repo_meta[key] = {
            "name": name,
            "source": self.redactor.apply(str(src)),
            "path": self.redactor.apply(str(main_repo)),
            "commit": head,
            "branch": branch,
            "source_ref": ref,
            "source_dirty": bool(dirty) if dirty else False,
            "mode": "no-clone" if self.opts.no_clone else "clean-clone",
        }
        st.metrics.update({
            "commit": head,
            "branch": branch,
            "source_ref": ref,
            "source_dirty": bool(dirty),
            "mode": "no-clone" if self.opts.no_clone else "clean-clone",
        })
        if dirty:
            if self.opts.no_clone:
                st.note("source checkout has uncommitted changes (left untouched)")
            else:
                st.note("source checkout has uncommitted changes; clean clone tests the selected ref only")
        st.finalize()
        return st

    # -- static checks ------------------------------------------------------
    def run_static(self, key: str) -> None:
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        # scanner self-test
        st = self.new_stage(key, f"{key}.check.scanner_self_test", "bullshit_scan.py self-test", "static")
        if not (repo / "tools/bullshit_scan.py").is_file():
            st.skip("tools/bullshit_scan.py not present")
        else:
            self.run(st, [self.python, "tools/bullshit_scan.py", "--self-test"], cwd=repo)
        st.finalize()

        # scanner check
        st = self.new_stage(key, f"{key}.check.scanner_check", "bullshit_scan.py --check", "static")
        art = self.artifacts_dir / key
        art.mkdir(parents=True, exist_ok=True)
        scan_json = art / "bullshit_scan.json"
        scan_md = art / "bullshit_scan.md"
        if not (repo / "tools/bullshit_scan.py").is_file():
            st.skip("tools/bullshit_scan.py not present")
        else:
            self.run(st, [self.python, "tools/bullshit_scan.py", ".", "--check",
                          "--json", str(scan_json), "--md", str(scan_md)], cwd=repo)
            st.metrics["report_json"] = str(scan_json.relative_to(self.workdir))
            st.metrics["report_md"] = str(scan_md.relative_to(self.workdir))
        st.finalize()

        # tracked python compile
        st = self.new_stage(key, f"{key}.check.py_compile", "py_compile tracked Python files", "static")
        res = run_process(["git", "ls-files", "-z", "--", "*.py"], cwd=repo, env=self.base_env, timeout=60)
        files = [f for f in res.stdout.split("\0") if f] if res.rc == 0 else []
        if res.rc != 0:
            st.skip("git ls-files failed")
        elif not files:
            st.skip("no tracked .py files")
        else:
            self.run(st, [self.python, "-m", "py_compile", *files], cwd=repo)
            st.metrics["files"] = len(files)
        st.finalize()

    # -- offline stages -----------------------------------------------------
    def run_offline(self, key: str) -> None:
        if key in ("A", "B"):
            self._offline_ab(key)
        else:
            self._offline_c(key)

    def _blood_pkg_fetch(self, key: str, kind: str, repo: Path) -> bool:
        """Fetch packages pinned by package.lock into this checkout's workspace receipt.

        Fresh clones have no workspace receipt; Blood keys receipts by checkout path,
        so `blood pkg fetch` must run inside each clone before check/build/test.
        Returns True when nothing was needed or the fetch succeeded.
        """
        ck = f"{key}:{kind}"
        if ck in self._pkg_fetched:
            return self._pkg_fetched[ck]
        ok = True
        if self.blood_path and (repo / "package.lock").is_file():
            st = self.new_stage(key, f"{key}.{kind}.pkg_fetch", "Fetch locked Blood packages", kind)
            self.run(st, [self.blood_path, "pkg", "fetch"], cwd=repo,
                     timeout=max(self.opts.timeout, 600))
            st.finalize()
            ok = st.status == PASS
        self._pkg_fetched[ck] = ok
        return ok

    def _offline_ab(self, key: str) -> None:
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        st = self.new_stage(key, f"{key}.offline.shader_build", "Compile Vulkan compute shaders", "offline")
        compiler = self.have_tool("glslangValidator") or self.have_tool("glslc")
        if not self.have_tool("bash"):
            st.skip("bash not found in PATH")
        elif not compiler:
            st.skip("glslangValidator/glslc not found in PATH")
        else:
            res = self.run(st, ["bash", "tools/build_vulkan.sh"], cwd=repo)
            if res.rc == 0:
                header = repo / "src/kernels/vulkan/vulkan_spirv.h"
                st.add_check("vulkan_spirv.h generated", header.is_file(), str(header.name))
                m = re.search(r"Vulkan shaders ok:\s*(\d+)\s+kernels", res.stdout)
                if m:
                    st.metrics["kernels"] = int(m.group(1))
                st.metrics["compiler"] = Path(compiler).name
        st.finalize()
        shader_ok = st.status == PASS

        if self.blood_path:
            self._blood_pkg_fetch(key, "offline", repo)

        st = self.new_stage(key, f"{key}.offline.blood_check", "blood check", "offline")
        if not self.blood_path:
            st.skip("blood compiler not found (use --blood or BLOOD_BIN)")
        else:
            self.run(st, [self.blood_path, "check"], cwd=repo)
        st.finalize()

        def blood_step(suffix, title, args, artifact=None, depends_shader=True):
            s = self.new_stage(key, f"{key}.offline.{suffix}", title, "offline")
            if not self.blood_path:
                s.skip("blood compiler not found (use --blood or BLOOD_BIN)")
            elif depends_shader and not shader_ok:
                s.skip("shader build skipped or failed")
            else:
                res = self.run(s, args, cwd=repo)
                if artifact and res.rc == 0:
                    out = repo / artifact
                    s.add_check(f"{artifact} binary created", self._executable(out),
                                f"size={out.stat().st_size if out.is_file() else 0}")
                if suffix.startswith("test_"):
                    m = re.search(
                        r"ok listed=\d+ picked=(\d+) executed=(\d+) passed=(\d+) failed=(\d+) skipped=(\d+) refused=(\d+)",
                        res.stdout)
                    expected = self.thresholds.get("offline", {}).get(key, {}).get(suffix)
                    if m:
                        counts = {
                            "picked": int(m.group(1)), "executed": int(m.group(2)),
                            "passed": int(m.group(3)), "failed": int(m.group(4)),
                            "skipped": int(m.group(5)), "refused": int(m.group(6)),
                        }
                        s.metrics.update(counts)
                        if expected is not None:
                            s.add_check(
                                f"blood test count: passed >= {expected} and failed == 0",
                                counts["passed"] >= expected and counts["failed"] == 0,
                                f"passed={counts['passed']} failed={counts['failed']} minimum={expected}",
                            )
                    elif expected is not None and res.rc == 0:
                        s.add_check("blood test summary parsed", False,
                                    "could not parse blood test summary line")
            s.finalize()
            return s

        build_bcpp_st = blood_step("build_bcpp", "Build bcpp CLI",
                                   [self.blood_path, "build", "bcpp.main", "--release", "-o", "bcpp"] if self.blood_path else [],
                                   artifact="bcpp")
        build_server_st = blood_step("build_server", "Build llama-blood-server",
                                     [self.blood_path, "build", "llama_blood_server.main", "--release",
                                      "-o", "llama-blood-server"] if self.blood_path else [],
                                     artifact="llama-blood-server")
        blood_step("test_src", "Run LFM3 and d1 Blood unit tests",
                   [self.blood_path, "test", "src", "-k", "lfm3", "-k", "d1", "--release"] if self.blood_path else [])
        if key == "B":
            blood_step("test_dory2_kv", "Run Dory2 KV cache Blood unit tests",
                       [self.blood_path, "test", "src", "-k", "dory2_kv", "--release"] if self.blood_path else [])
            blood_step("test_cli", "Run CLI Blood unit tests",
                       [self.blood_path, "test", "src", "-k", "CLI", "--release"] if self.blood_path else [])
        blood_step("test_server", "Run LFM3 server Blood tests",
                   [self.blood_path, "test", "server", "-k", "LFM3", "--release"] if self.blood_path else [])

        script_name = "tests/check_cli_ux.sh" if key == "A" else "tests/check_cli_usage.sh"
        suffix = "cli_ux" if key == "A" else "cli_usage"
        needle = "CLI UX PASS" if key == "A" else "CLI USAGE CHECKS PASSED"
        st = self.new_stage(key, f"{key}.offline.{suffix}", "CLI/server help, usage and exit codes (offline)", "offline")
        if not (repo / script_name).is_file():
            st.skip(f"{script_name} not present in this checkout")
        elif build_bcpp_st.status != PASS or build_server_st.status != PASS:
            st.skip("bcpp or llama-blood-server build unavailable")
        else:
            env = {"BCPP": "./bcpp"}
            if key == "A":
                env["SERVER"] = "./llama-blood-server"
            else:
                env["SERVER_BIN"] = "./llama-blood-server"
            res = self.run(st, ["bash", script_name], cwd=repo, env_extra=env)
            combined = res.stdout + "\n" + res.stderr
            st.add_check(f"output contains {needle!r}", needle in combined,
                         self.redactor.apply(tail_text(combined, 200)))
        st.finalize()

    def _find_vulkan_include(self) -> str | None:
        candidates: list[Path] = []
        if self.opts.vulkan_include:
            candidates.append(Path(self.opts.vulkan_include).expanduser())
        env_inc = os.environ.get("NEUTRINO_VULKAN_INCLUDE")
        if env_inc:
            candidates.append(Path(env_inc).expanduser())
        candidates += [Path("/usr/include"), Path("/usr/local/include")]
        bases = [self.root, self.repo_dirs.get("C") or self.root / "neutrino-linux", self.repo_dirs.get("B") or self.root / "llama-blood-dory2"]
        for base in bases:
            for rel in (
                Path(".toolchain/vulkan-headers/usr/include"),
                Path("llama-blood-dory2/.toolchain/vulkan-headers/usr/include"),
                Path("neutrino-linux/.toolchain/vulkan-headers/usr/include"),
                Path("llama-blood-lfm3/.toolchain/vulkan-headers/usr/include"),
            ):
                candidates.append(Path(base) / rel)
        seen = set()
        for cand in candidates:
            s = str(cand)
            if s in seen:
                continue
            seen.add(s)
            if (cand / "vulkan" / "vulkan.h").is_file():
                return s
        return None

    def _ensure_c_python(self, key: str, kind: str) -> str | None:
        if self._c_py_initialized:
            return self.c_python
        self._c_py_initialized = True
        st = self.new_stage(key, f"{key}.{kind}.python_env", "Resolve Python with C frontend dependencies", kind)
        probe = "import numpy, jinja2, tokenizers"
        venv_dir = Path(self.opts.c_venv) if self.opts.c_venv else self.workdir / "venv-c"

        def probe_py(cand) -> bool:
            if not cand:
                return False
            p = Path(str(cand)).expanduser()
            if cand != "python3" and not (p.is_file() and os.access(p, os.X_OK)):
                return False
            res = run_process([str(cand), "-c", probe], env=self.base_env, timeout=120)
            return res.rc == 0

        candidates: list[str] = []
        if self.opts.c_python:
            candidates.append(self.opts.c_python)
        candidates.append(str(venv_dir / "bin" / "python"))
        candidates.append(sys.executable)
        p3 = self.have_tool("python3")
        if p3:
            candidates.append(p3)
        seen = set()
        for cand in candidates:
            if not cand or cand in seen:
                continue
            seen.add(cand)
            if probe_py(cand):
                if cand == "python3":
                    cand = self.have_tool("python3") or cand
                self.c_python = str(cand)
                self.redactor.add(self.c_python, "<C_PYTHON>")
                st.add_check("python with numpy/jinja2/tokenizers", True,
                             f"{self.redactor.apply(self.c_python)}")
                st.finalize()
                return self.c_python
        if self.opts.c_python:
            st.skip("configured C python lacks numpy/jinja2/tokenizers (C_PY/--c-python)")
            st.finalize()
            return None
        base_py = self.have_tool("python3") or sys.executable
        vpy = venv_dir / "bin" / "python"
        if not vpy.exists():
            res = self.run(st, [base_py, "-m", "venv", str(venv_dir)], cwd=self.workdir, timeout=300)
            if res.rc != 0:
                st.skip("could not create external C venv; set C_PY or C_VENV")
                st.finalize()
                return None
        if not probe_py(str(vpy)):
            pip = venv_dir / "bin" / "pip"
            res = self.run(st, [str(pip), "install", "tokenizers>=0.20,<1.0", "jinja2", "numpy"],
                           cwd=self.workdir, timeout=900, allow_nonzero=True)
            if res.rc != 0 or not probe_py(str(vpy)):
                st.skip("C python dependencies unavailable (pip install failed); set C_PY/C_VENV")
                st.finalize()
                return None
        self.c_python = str(vpy)
        self.redactor.add(self.c_python, "<C_PYTHON>")
        st.add_check("python with numpy/jinja2/tokenizers", True, self.redactor.apply(self.c_python))
        st.finalize()
        return self.c_python

    def _ensure_c_build(self, key: str, kind: str, force: bool = False) -> bool:
        repo = self.repo_dirs.get(key)
        if repo is None:
            return False
        if not force and self._c_build_ok is not None:
            return self._c_build_ok
        if not force and self._executable(repo / "build" / "test_kernels") and self._executable(repo / "build" / "bench_graph") \
                and (repo / "build" / "libneutrino_ffi.so").is_file():
            self._c_build_ok = True
            return True
        st = self.new_stage(key, f"{key}.{kind}.cmake_configure", "Configure CMake/Ninja build", kind)
        missing = [t for t in ("cmake", "ninja", "glslc") if not self.have_tool(t)]
        inc = self._find_vulkan_include()
        blocker = None
        if missing:
            blocker = "missing tools: " + ", ".join(missing)
        elif inc is None:
            blocker = "Vulkan headers not found (set NEUTRINO_VULKAN_INCLUDE or provide local .toolchain headers)"
        if blocker:
            st.skip(blocker)
            st.finalize()
            self._c_build_ok = False
            return False
        if inc:
            st.metrics["vulkan_include"] = self.redactor.apply(inc)
        args = ["cmake", "-S", ".", "-B", "build", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_INCLUDE_PATH={inc}", f"-DVulkan_INCLUDE_DIR={inc}"]
        self.run(st, args, cwd=repo)
        st.finalize()
        if st.status != PASS:
            self._c_build_ok = False
            return False
        st2 = self.new_stage(key, f"{key}.{kind}.cmake_build", "Build C++ targets with Ninja", kind)
        res = self.run(st2, ["cmake", "--build", "build", "-j", str(self.opts.jobs)], cwd=repo)
        if res.rc == 0:
            st2.add_check("libneutrino_ffi.so built", (repo / "build" / "libneutrino_ffi.so").is_file(), "")
            st2.add_check("test_kernels built", self._executable(repo / "build" / "test_kernels"), "")
            st2.add_check("bench_graph built", self._executable(repo / "build" / "bench_graph"), "")
        st2.finalize()
        self._c_build_ok = st2.status == PASS
        return self._c_build_ok

    def _ensure_c_shim(self) -> str | None:
        if not self.c_python:
            return None
        shim_dir = self.workdir / "bin" / "c-python"
        shim_dir.mkdir(parents=True, exist_ok=True)
        body = "#!/bin/sh\nexec " + shlex.quote(self.c_python) + ' "$@"\n'
        for name in ("python3", "python"):
            p = shim_dir / name
            p.write_text(body, encoding="utf-8")
            p.chmod(0o755)
        return str(shim_dir)

    def _offline_c(self, key: str) -> None:
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        py = self._ensure_c_python(key, "offline")
        build_ok = self._ensure_c_build(key, "offline", force=True)

        st = self.new_stage(key, f"{key}.offline.shader_validation", "Validate GLSL shaders with spirv-val", "offline")
        if not self.have_tool("glslc") or not self.have_tool("spirv-val"):
            st.skip("glslc or spirv-val not found in PATH")
        elif not (repo / "scripts/validate_shaders.sh").is_file():
            st.skip("scripts/validate_shaders.sh not present")
        else:
            self.run(st, ["sh", "scripts/validate_shaders.sh"], cwd=repo)
        st.finalize()

        st = self.new_stage(key, f"{key}.offline.test_kernels", "Run synthetic kernel tests", "offline")
        if not build_ok:
            st.skip("native build skipped or failed")
        elif not self._executable(repo / "build" / "test_kernels"):
            st.skip("build/test_kernels not built")
        else:
            self.run(st, ["./build/test_kernels"], cwd=repo)
        st.finalize()

        lib_path = repo / "build" / "libneutrino_ffi.so"
        base_c_env = {"NEUTRINO_LIB": str(lib_path)} if build_ok else {}

        for suffix, title, script in (
            ("test_frontend", "Frontend tests", "tests/test_frontend.py"),
            ("test_fuzz", "Fuzz/error-handling tests", "tests/test_fuzz.py"),
            ("test_security", "Security hardening tests", "tests/test_security.py"),
        ):
            st = self.new_stage(key, f"{key}.offline.{suffix}", title, "offline")
            if not py:
                st.skip("C Python environment unavailable")
            elif not build_ok:
                st.skip("native build skipped or failed")
            else:
                self.run(st, [py, script], cwd=repo, env_extra=base_c_env)
            st.finalize()

        st = self.new_stage(key, f"{key}.offline.test_harness", "C test harness report", "offline")
        report_path = self.artifacts_dir / key / "test-report.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if not py:
            st.skip("C Python environment unavailable")
        elif not build_ok:
            st.skip("native build skipped or failed")
        else:
            res = self.run(st, [py, "tests/test_harness.py", "--json", str(report_path)], cwd=repo,
                           env_extra=base_c_env)
            obs = {"passed": None, "failed": None}
            if report_path.is_file():
                try:
                    data = json.loads(report_path.read_text(encoding="utf-8"))
                    summary = data.get("summary", {}) if isinstance(data, dict) else {}
                    obs = {"passed": summary.get("passed"), "failed": summary.get("failed")}
                    st.metrics.update(obs)
                    n_skipped = summary.get("skipped")
                    if n_skipped is not None:
                        st.metrics["skipped"] = n_skipped
                except (OSError, ValueError) as exc:
                    st.note(f"test report unreadable: {exc}")
            checks, _ = evaluate_gate(self.rules("C.harness_report"), obs)
            st.checks.extend(checks)
            if res.rc != 0:
                st.note("test_harness exited nonzero")
        st.finalize()

        st = self.new_stage(key, f"{key}.offline.deep_test", "Deep offline QA suite", "offline")
        shim = self._ensure_c_shim()
        if not build_ok:
            st.skip("native build skipped or failed")
        elif not (repo / "scripts/deep_test.sh").is_file():
            st.skip("scripts/deep_test.sh not present")
        else:
            env = {"NEUTRINO_LIB": str(lib_path)}
            if shim:
                env["PATH"] = shim + os.pathsep + self.base_env.get("PATH", "")
            self.run(st, ["sh", "scripts/deep_test.sh"], cwd=repo, env_extra=env)
        st.finalize()

        st = self.new_stage(key, f"{key}.offline.test_server_fast", "Fast server tests (NEUTRINO_SKIP_SLOW=1, fake weights)", "offline")
        fake_gen = repo / "tests/fake_weights.py"
        fake_dir = self.workdir / "fake-weights"
        fake_weights = fake_dir / "good.weights"
        if not py:
            st.skip("C Python environment unavailable")
        elif not build_ok:
            st.skip("native build skipped or failed")
        elif not fake_gen.is_file():
            st.skip("tests/fake_weights.py not present")
        else:
            gen_res = None
            if not fake_weights.is_file():
                fake_dir.mkdir(parents=True, exist_ok=True)
                gen_res = self.run(st, [py, "tests/fake_weights.py", str(fake_dir)], cwd=repo, timeout=300)
            if (gen_res is not None and gen_res.rc != 0) or not fake_weights.is_file():
                st.skip("could not generate synthetic fake weights (tests/fake_weights.py)")
                st.finalize()
                return
            link = repo / "models" / "neutrino-2-mac.weights"
            try:
                if link.is_symlink() and not link.exists():
                    link.unlink()
                if not link.exists():
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(fake_weights.resolve())
                    st.note("linked repo-local models/neutrino-2-mac.weights -> synthetic good.weights (no real weights)")
                else:
                    st.note("repo-local models/neutrino-2-mac.weights already exists; left untouched")
            except OSError as exc:
                st.skip(f"could not expose fake weights at repo-local path: {exc}")
                st.finalize()
                return
            env = dict(base_c_env)
            env["NEUTRINO_SKIP_SLOW"] = "1"
            self.run(st, [py, "tests/test_server.py"], cwd=repo, env_extra=env)
        st.finalize()

    # -- GPU preflight ------------------------------------------------------
    @staticmethod
    def _mem_available_mib() -> int | None:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _gpu_preflight(self, key: str) -> None:
        st = self.new_stage(key, f"{key}.gpu.preflight", "GPU preflight (flock, pgrep, available memory)", "gpu")
        st.metrics["gpu_lock"] = self.redactor.apply(str(self.gpu_lock))
        blockers: list[str] = []
        lock_ok = bool(self.have_tool("flock"))
        st.add_check("flock available", lock_ok, self.have_tool("flock") or "")
        if lock_ok:
            try:
                self.gpu_lock.parent.mkdir(parents=True, exist_ok=True)
                st.add_check("GPU lock directory writable", os.access(self.gpu_lock.parent, os.W_OK),
                             str(self.gpu_lock.parent.name))
            except OSError as exc:
                blockers.append(f"GPU lock directory not writable: {exc}")
        else:
            blockers.append("flock not found in PATH")

        pattern = self.thresholds.get("gpu", {}).get(
            "foreign_process_pattern", r"(^|/)(bcpp|llama-blood-server|llama-server|neutrino)( |$)")
        if not self.have_tool("pgrep"):
            blockers.append("pgrep not found in PATH")
        else:
            res = run_process(["pgrep", "-af", pattern], env=self.base_env, timeout=30)
            lines = []
            for line in res.stdout.splitlines():
                if not line.strip():
                    continue
                first = line.split(None, 1)[0]
                if first == str(os.getpid()) or "pgrep" in line:
                    continue
                lines.append(line)
            st.commands.append({
                "command": self.redactor.apply(f"pgrep -af {shlex.quote(pattern)}"),
                "cwd": self.redactor.apply(str(self.root)),
                "exit_code": res.rc,
                "duration_s": res.duration_s,
                "timed_out": False,
                "locked": False,
                "status": PASS,
                "stdout_tail": self.redactor.apply(tail_text(res.stdout, 1000)),
                "stderr_tail": self.redactor.apply(tail_text(res.stderr, 1000)),
            })
            st.metrics["foreign_processes"] = len(lines)
            if lines:
                sample = "; ".join(self.redactor.apply(x) for x in lines[:3])
                blockers.append(f"foreign GPU process running: {sample}")
                st.add_check("no foreign GPU process", False, sample)
            else:
                st.add_check("no foreign GPU process", True, "pgrep found none")

        req_mb = self.opts.min_avail_mb or int(self.thresholds.get("gpu", {}).get("min_available_mib", {}).get(key, 2048))
        avail = self._mem_available_mib()
        st.metrics["required_available_mib"] = req_mb
        if avail is None:
            blockers.append("cannot read MemAvailable from /proc/meminfo")
        else:
            st.metrics["available_mib"] = avail
            if avail < req_mb:
                blockers.append(f"available memory {avail} MiB < required {req_mb} MiB")
                st.add_check("available memory", False, f"{avail} MiB < {req_mb} MiB")
            else:
                st.add_check("available memory", True, f"{avail} MiB >= {req_mb} MiB")

        model_summary = {}
        for mk, path in self.models.items():
            model_summary[mk] = {
                "configured": bool(path),
                "exists": bool(path and Path(path).is_file()),
                "name": Path(path).name if path else None,
            }
        st.notes.append("models: " + json.dumps(model_summary, sort_keys=True))
        if blockers:
            st.skip("; ".join(blockers))
            self.gpu_ready[key] = False
            self.gpu_reason[key] = "; ".join(blockers)
        else:
            self.gpu_ready[key] = True
            self.gpu_reason[key] = ""
        st.finalize()

    def _gpu_stage_ready(self, key: str, st: StageResult, models: tuple[str, ...] = ()) -> bool:
        if not self.gpu_ready.get(key):
            st.skip(f"GPU preflight not passed: {self.gpu_reason.get(key, 'not ready')}")
            return False
        for mk in models:
            path = self.models.get(mk)
            if not path:
                st.skip(f"model not configured: {mk} (set env/flag; see README)")
                return False
            if not Path(path).is_file():
                st.skip(f"model file not found for {mk}: {Path(path).name}")
                return False
        return True

    def _apply_gate(self, st: StageResult, rules: dict, observed: dict) -> bool:
        checks, ok = evaluate_gate(rules, observed)
        st.checks.extend(checks)
        for k, v in observed.items():
            if v is not None:
                st.metrics[k] = v
        return ok

    def _ensure_ab_binaries(self, key: str, kind: str, need_bcpp: bool = True,
                            need_server: bool = True, require_header: bool = False) -> tuple[bool, str]:
        repo = self.repo_dirs.get(key)
        if repo is None:
            return False, "no checkout"
        cache_key = f"{key}:{kind}:{need_bcpp}:{need_server}:{require_header}"
        if cache_key in self._ab_bins:
            return self._ab_bins[cache_key]
        bcpp = repo / "bcpp"
        server = repo / "llama-blood-server"
        header = repo / "src/kernels/vulkan/vulkan_spirv.h"
        need_b = need_bcpp and not self._executable(bcpp)
        need_s = need_server and not self._executable(server)
        header_ok = header.is_file()
        if (require_header and not header_ok) or ((need_b or need_s) and not header_ok):
            st = self.new_stage(key, f"{key}.{kind}.shader_build", "Build Vulkan shader header (prerequisite)", kind)
            compiler = self.have_tool("glslangValidator") or self.have_tool("glslc")
            if not compiler:
                st.skip("glslangValidator/glslc not found in PATH")
            else:
                res = self.run(st, ["bash", "tools/build_vulkan.sh"], cwd=repo)
                if res.rc == 0:
                    st.add_check("vulkan_spirv.h generated", header.is_file(), header.name)
            st.finalize()
            header_ok = st.status == PASS and header.is_file()
        result: tuple[bool, str] = (True, "binaries present")
        if (need_b or need_s) and not header_ok:
            result = (False, "Vulkan shader header unavailable (glslangValidator/glslc missing or build failed)")
        elif need_b or need_s:
            if not self.blood_path:
                result = (False, "blood compiler unavailable (set --blood or BLOOD_BIN)")
            else:
                self._blood_pkg_fetch(key, kind, repo)
                ok = True
                if need_b:
                    st = self.new_stage(key, f"{key}.{kind}.build_bcpp", "Build bcpp CLI (prerequisite)", kind)
                    res = self.run(st, [self.blood_path, "build", "bcpp.main", "--release", "-o", "bcpp"], cwd=repo)
                    if res.rc == 0:
                        st.add_check("bcpp binary created", self._executable(bcpp), bcpp.name)
                    st.finalize()
                    ok = ok and st.status == PASS
                if ok and need_s:
                    st = self.new_stage(key, f"{key}.{kind}.build_server", "Build llama-blood-server (prerequisite)", kind)
                    res = self.run(st, [self.blood_path, "build", "llama_blood_server.main", "--release",
                                        "-o", "llama-blood-server"], cwd=repo)
                    if res.rc == 0:
                        st.add_check("llama-blood-server binary created", self._executable(server), server.name)
                    st.finalize()
                    ok = ok and st.status == PASS
                result = (ok, "binaries built" if ok else "binary build failed")
        if require_header and not header.is_file():
            result = (False, "vulkan_spirv.h missing")
        self._ab_bins[cache_key] = result
        return result

    def _ab_bins_ok(self, key: str, kind: str) -> tuple[bool, str]:
        return self._ab_bins.get(f"{key}:{kind}", (False, "binaries not prepared"))

    def _artifact(self, *parts: str) -> Path:
        p = self.artifacts_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _measure(self, st: StageResult, label: str, argv: list[str], cwd: Path,
                 env_extra: dict | None = None, timeout: float | None = None):
        """Run argv under flock via harness.py _measure and return (result, metrics, stdout_path)."""
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        mpath = self._artifact(st.repo, f"measure_{safe_label}.json")
        spath = self._artifact(st.repo, f"measure_{safe_label}.stdout")
        epath = self._artifact(st.repo, f"measure_{safe_label}.stderr")
        for p in (mpath, spath, epath):
            if p.exists():
                p.unlink()
        wrap = [sys.executable, str(Path(__file__).resolve()), "_measure",
                "--metrics", str(mpath), "--stdout", str(spath), "--stderr", str(epath), "--"] + [str(a) for a in argv]
        res = self.run(st, wrap, cwd=cwd, env_extra=env_extra, timeout=timeout, lock=True)
        metrics: dict = {}
        if mpath.is_file():
            try:
                metrics = json.loads(mpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                metrics = {}
        if metrics:
            st.metrics[label] = {k: metrics.get(k) for k in ("wall_s", "peak_rss_kb", "peak_anon_kb", "returncode")}
        return res, metrics, spath

    # -- GPU gates: A -------------------------------------------------------
    def _run_gpu_a(self) -> None:
        key = "A"
        self._gpu_preflight(key)
        if self.gpu_ready.get(key):
            self._ab_bins[f"{key}:gpu"] = self._ensure_ab_binaries(key, "gpu", True, True, False)
        else:
            self._ab_bins[f"{key}:gpu"] = (False, self.gpu_reason.get(key, "preflight failed"))
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        bin_ok, bin_reason = self._ab_bins_ok(key, "gpu")

        # --- parity
        for tag, mk in (("official", "a_official"), ("cyber", "a_cyber")):
            st = self.new_stage(key, f"{key}.gpu.parity_{tag}", f"Greedy parity ({tag}) 20/20 exact", "gpu")
            if not self._gpu_stage_ready(key, st, (mk,)):
                st.finalize()
                continue
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
                st.finalize()
                continue
            oracle = self.oracles.get(tag) or (repo / "tests/oracle" / f"oracle_{tag}_g10.json")
            if not oracle or not Path(oracle).is_file():
                st.skip(f"oracle not available for {tag} (expected tests/oracle/oracle_{tag}_g10.json or --oracle-{tag}/ORACLE_{tag.upper()})")
                st.finalize()
                continue
            self.redactor.add(str(oracle), f"<ORACLE:{tag}>")
            res = self.run(st, [self.python, "tests/check_lfm3_parity.py", self.models[mk], "./bcpp",
                                "--oracle", str(oracle)], cwd=repo, lock=True)
            obs = parse_parity_exact(res.stdout)
            self._apply_gate(st, self.rules("A.parity"), obs)
            st.finalize()

        # --- chat oracle, template crosscheck, replay
        text_gates = [
            ("chat_oracle_cyber", "Cyber chat oracle", "a_cyber", "tests/check_lfm3_chat_oracle.py", "CHAT_ORACLE PASS"),
            ("template_official", "Template crosscheck (official)", "a_official", "tests/check_lfm3_template_crosscheck.py", "TEMPLATE_CROSSCHECK PASS"),
            ("template_cyber", "Template crosscheck (cyber)", "a_cyber", "tests/check_lfm3_template_crosscheck.py", "TEMPLATE_CROSSCHECK PASS"),
            ("replay_official", "Deterministic replay (official)", "a_official", "tests/check_lfm3_replay.py", "REPLAY PASS"),
            ("replay_cyber", "Deterministic replay (cyber)", "a_cyber", "tests/check_lfm3_replay.py", "REPLAY PASS"),
        ]
        for suffix, title, mk, script, needle in text_gates:
            st = self.new_stage(key, f"{key}.gpu.{suffix}", title, "gpu")
            if not self._gpu_stage_ready(key, st, (mk,)):
                st.finalize()
                continue
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
                st.finalize()
                continue
            if not (repo / script).is_file():
                st.skip(f"{script} not present")
                st.finalize()
                continue
            res = self.run(st, [self.python, script, self.models[mk], "./bcpp"], cwd=repo, lock=True)
            combined = res.stdout + "\n" + res.stderr
            st.add_check(f"output contains {needle!r}", needle in combined,
                         self.redactor.apply(tail_text(combined, 200)))
            st.finalize()

        # --- longctx 4096
        st = self.new_stage(key, f"{key}.gpu.longctx_4096", "Long-context 4096 prefill/boundary", "gpu")
        if self._gpu_stage_ready(key, st, ("a_official",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            else:
                cfg = self.thresholds.get("A", {}).get("longctx", {"ctx": 4096, "n": 8})
                port = self._validate_port(self.port("A_longctx"))
                artifact = self._artifact(key, "longctx_4096.json")
                res = self.run(st, [self.python, "tests/check_lfm3_longctx.py", self.models["a_official"], "./bcpp",
                                    "--ctx", str(cfg.get("ctx", 4096)), "--n", str(cfg.get("n", 8)),
                                    "--port", str(port), "--out", str(artifact)],
                               cwd=repo, lock=True)
                st.add_check("output contains 'LONGCTX PASS'", "LONGCTX PASS" in (res.stdout + res.stderr), "")
                peak_kb = None
                if artifact.is_file():
                    try:
                        data = json.loads(artifact.read_text(encoding="utf-8"))
                        rss_vals = [r.get("peak_rss_mib") for r in data.get("results", {}).values()
                                    if isinstance(r, dict) and isinstance(r.get("peak_rss_mib"), (int, float))]
                        if rss_vals:
                            peak_kb = int(max(rss_vals) * 1024)
                    except (OSError, ValueError, AttributeError):
                        pass
                self._apply_gate(st, self.rules("A.longctx_4096"), {"peak_rss_kb": peak_kb})
        st.finalize()

        # --- d1 fixtures (wall/RSS/fallback equality)
        st = self.new_stage(key, f"{key}.gpu.d1_fixtures", "d1 decision fixtures (expected, wall, RSS, fallback)", "gpu")
        if self._gpu_stage_ready(key, st, ("a_d1",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            else:
                fixtures_dir = repo / "tests/fixtures/d1"
                reqs = sorted(p for p in fixtures_dir.glob("req*.json")
                              if not p.name.endswith(".expected.json")) if fixtures_dir.is_dir() else []
                if not reqs:
                    st.skip("no d1 request fixtures under tests/fixtures/d1")
                else:
                    max_wall = 0.0
                    max_rss = None
                    max_anon = None
                    all_expected = True
                    all_fallback = True
                    for req in reqs:
                        rel = str(req.relative_to(repo))
                        expected_path = req.with_name(req.stem + ".expected.json")
                        res, metrics, spath = self._measure(
                            st, f"d1_{req.stem}",
                            ["./bcpp", "d1", self.models["a_d1"], "--request", rel, "--ctx", "4096"],
                            cwd=repo,
                        )
                        if res.rc != 0 or metrics.get("returncode") != 0:
                            all_expected = False
                            all_fallback = False
                            st.add_check(f"{req.stem}: primary run", False, f"rc={res.rc}")
                            continue
                        wall = metrics.get("wall_s")
                        if isinstance(wall, (int, float)):
                            max_wall = max(max_wall, wall)
                        rss = metrics.get("peak_rss_kb")
                        if isinstance(rss, (int, float)):
                            max_rss = rss if max_rss is None else max(max_rss, rss)
                        anon = metrics.get("peak_anon_kb")
                        if isinstance(anon, (int, float)):
                            max_anon = anon if max_anon is None else max(max_anon, anon)
                        out_bytes = spath.read_bytes() if spath.is_file() else b""
                        # expected comparison
                        exp_ok = False
                        if expected_path.is_file() and out_bytes:
                            try:
                                exp_ok = json.loads(out_bytes.decode("utf-8", "replace")) == json.loads(
                                    expected_path.read_text(encoding="utf-8"))
                            except ValueError:
                                exp_ok = out_bytes.strip() == expected_path.read_bytes().strip()
                        all_expected = all_expected and exp_ok
                        st.add_check(f"{req.stem}: matches expected JSON", exp_ok, expected_path.name)
                        # fallback comparison
                        fres, fmetrics, fspath = self._measure(
                            st, f"d1_{req.stem}_fallback",
                            ["./bcpp", "d1", self.models["a_d1"], "--request", rel, "--ctx", "4096"],
                            cwd=repo, env_extra={"BCPP_NO_HOST_IMPORT": "1"},
                        )
                        fbytes = fspath.read_bytes() if fspath.is_file() else b""
                        fb_ok = fres.rc == 0 and fmetrics.get("returncode") == 0 and bool(out_bytes) and fbytes == out_bytes
                        all_fallback = all_fallback and fb_ok
                        st.add_check(f"{req.stem}: fallback byte-identical", fb_ok, f"rc={fres.rc}")
                    obs = {
                        "max_wall_s": max_wall if reqs else None,
                        "max_rss_kb": max_rss,
                        "max_anon_kb": max_anon,
                        "expected_equal": all_expected if reqs else None,
                        "fallback_equal": all_fallback if reqs else None,
                    }
                    self._apply_gate(st, self.rules("A.d1"), obs)
                    st.metrics["fixtures"] = len(reqs)
        st.finalize()

        # --- shared_3072 benchmarks
        for tag, mk in (("official", "a_official"), ("cyber", "a_cyber")):
            st = self.new_stage(key, f"{key}.gpu.bench_shared_3072_{tag}", f"shared_3072 benchmark ({tag})", "gpu")
            if not self._gpu_stage_ready(key, st, (mk,)):
                st.finalize()
                continue
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
                st.finalize()
                continue
            artifact = self._artifact(key, f"bench_{tag}_shared_3072.json")
            prompt_file = repo / "tests/prompts/shared_3072.txt"
            if not prompt_file.is_file():
                st.skip("tests/prompts/shared_3072.txt not present")
                st.finalize()
                continue
            self.run(st, [self.python, "bench/bench_lfm3.py", self.models[mk], "--bin", "./bcpp",
                          "--file", "tests/prompts/shared_3072.txt", "--n", "32", "--ctx", "4096",
                          "--rounds", "3", "--warmup", "1", "--label", f"{tag}_shared_3072",
                          "--out", str(artifact)], cwd=repo, lock=True)
            observed = {"decode_tok_s": None, "prefill_tok_s": None,
                        "tokens_stable": None, "tokens_equal_ref": None}
            if artifact.is_file():
                try:
                    data = json.loads(artifact.read_text(encoding="utf-8"))
                    ref_path = repo / "bench/results" / f"blood_{tag}_shared_3072.json"
                    ref = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.is_file() else {}
                    observed = {
                        "decode_tok_s": data.get("decode_tok_s_median"),
                        "prefill_tok_s": data.get("prefill_tok_s_median"),
                        "tokens_stable": data.get("tokens_stable"),
                        "tokens_equal_ref": bool(ref) and data.get("tokens") == ref.get("tokens"),
                    }
                    st.metrics["prompt_tokens"] = data.get("prompt_tokens")
                except (OSError, ValueError):
                    pass
            self._apply_gate(st, self.rules("A.shared_3072"), observed)
            st.finalize()

        # --- Hello memory + fallback equality
        for tag, mk in (("official", "a_official"), ("cyber", "a_cyber")):
            st = self.new_stage(key, f"{key}.gpu.hello_{tag}", f"Hello memory/fallback ({tag})", "gpu")
            if not self._gpu_stage_ready(key, st, (mk,)):
                st.finalize()
                continue
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
                st.finalize()
                continue
            base_args = ["./bcpp", "lfm3", self.models[mk], "--prompt", "Hello", "-n", "8", "--ctx", "4096", "--json"]
            res, metrics, spath = self._measure(st, f"hello_{tag}", base_args, cwd=repo)
            fres, fmetrics, fspath = self._measure(st, f"hello_{tag}_fallback", base_args, cwd=repo,
                                                   env_extra={"BCPP_NO_HOST_IMPORT": "1"})
            primary = parse_last_json(spath.read_text(encoding="utf-8", errors="replace")) if spath.is_file() else None
            fallback = parse_last_json(fspath.read_text(encoding="utf-8", errors="replace")) if fspath.is_file() else None
            fallback_equal = False
            if isinstance(primary, dict) and isinstance(fallback, dict):
                fallback_equal = all(primary.get(k) == fallback.get(k) for k in ("prompt_ids", "tokens"))
                if "prompt_ids" not in primary and "prompt_ids" not in fallback:
                    fallback_equal = primary.get("tokens") == fallback.get("tokens")
            obs = {
                "max_rss_kb": metrics.get("peak_rss_kb"),
                "max_anon_kb": metrics.get("peak_anon_kb"),
                "fallback_equal": fallback_equal if res.rc == 0 and fres.rc == 0 else False,
            }
            self._apply_gate(st, self.rules("A.hello"), obs)
            st.finalize()

        # --- live server e2e
        st = self.new_stage(key, f"{key}.gpu.server_e2e", "Live server e2e (OpenAI/Anthropic, cache)", "gpu")
        if self._gpu_stage_ready(key, st, ("a_official", "a_cyber")):
            if not bin_ok:
                st.skip(f"binary unavailable: {bin_reason}")
            elif not SERVER_E2E.is_file():
                st.skip("scripts/server_e2e.py helper not present")
            else:
                cfg = self.thresholds.get("A", {}).get("server_e2e", {})
                port = self._validate_port(self.port("A"))
                artifact = self._artifact(key, "server_e2e.json")
                res = self.run(st, [sys.executable, str(SERVER_E2E), "--backend", "a",
                                    "--server", str(repo / "llama-blood-server"), "--bcpp", str(repo / "bcpp"),
                                    "--cwd", str(repo),
                                    "--official-model", self.models["a_official"],
                                    "--cyber-model", self.models["a_cyber"],
                                    "--port", str(port), "--ctx", str(cfg.get("ctx", 4096)),
                                    "--out", str(artifact), "--log-dir", str(artifact.parent)],
                               cwd=repo, lock=True)
                st.add_check("output contains 'SERVER_E2E_A PASS'",
                             "SERVER_E2E_A PASS" in (res.stdout + res.stderr), "")
                passed = None
                if artifact.is_file():
                    try:
                        passed = json.loads(artifact.read_text(encoding="utf-8")).get("passed")
                    except (OSError, ValueError):
                        passed = None
                self._apply_gate(st, self.rules("A.server_e2e"), {"passed": passed})
        st.finalize()

    # -- GPU gates: B -------------------------------------------------------
    def _run_gpu_b(self) -> None:
        key = "B"
        self._gpu_preflight(key)
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        if self.gpu_ready.get(key):
            self._ab_bins["B:header"] = self._ensure_ab_binaries(key, "gpu", need_bcpp=False,
                                                                 need_server=False, require_header=True)
            self._ab_bins["B:gpu"] = self._ensure_ab_binaries(key, "gpu", True, True, False)
        else:
            self._ab_bins["B:gpu"] = (False, self.gpu_reason.get(key, "preflight failed"))
        bin_ok, bin_reason = self._ab_bins["B:gpu"]
        header_ok, header_reason = self._ab_bins.get("B:header", (False, bin_reason))

        def stage_env(extra):
            env = {}
            if self.models.get("b_dory2"):
                env["DORY2_MODEL"] = self.models["b_dory2"]
            env["BCPP"] = str(repo / "bcpp")
            env["SERVER_BIN"] = str(repo / "llama-blood-server")
            env["GPU_LOCK"] = str(self.gpu_lock)
            if self.opts.llama_tokenize:
                env["LLAMA_TOKENIZE"] = self.opts.llama_tokenize
            env.update(extra)
            return env

        # --- c-parity (needs shader header + gcc; no model; script self-locks GPU children)
        st = self.new_stage(key, f"{key}.gpu.c_parity", "Dory2 C kernel/KV parity (CPU vs Vulkan)", "gpu")
        if not self.gpu_ready.get(key):
            st.skip(f"GPU preflight not passed: {self.gpu_reason.get(key, 'not ready')}")
        elif not header_ok:
            st.skip(f"shader header unavailable: {header_reason}")
        elif not self.have_tool("gcc"):
            st.skip("gcc not found in PATH")
        elif not (repo / "tests/verify_dory2.sh").is_file():
            st.skip("tests/verify_dory2.sh not present")
        else:
            res = self.run(st, ["bash", "tests/verify_dory2.sh", "c-parity"], cwd=repo,
                           env_extra=stage_env({}), lock=False, timeout=max(self.opts.timeout, 1800))
            st.add_check("output contains 'DORY2 C PARITY PASS'",
                         "DORY2 C PARITY PASS" in (res.stdout + res.stderr), "")
            st.note("script self-serializes Vulkan children via GPU_LOCK (no outer flock)")
        st.finalize()

        # --- tokenizer
        st = self.new_stage(key, f"{key}.gpu.tokenizer", "Tokenizer parity vs llama-tokenize (12/12)", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            elif not self.opts.llama_tokenize:
                st.skip("llama-tokenize not configured (set --llama-tokenize or LLAMA_TOKENIZE)")
            elif not Path(self.opts.llama_tokenize).is_file():
                st.skip(f"llama-tokenize file not found: {Path(self.opts.llama_tokenize).name}")
            else:
                res = self.run(st, ["bash", "tests/verify_dory2.sh", "tokenizer"], cwd=repo,
                               env_extra=stage_env({}), lock=True)
                obs = parse_tokenizer_parity(res.stdout + "\n" + res.stderr)
                self._apply_gate(st, self.rules("B.tokenizer"), obs)
        st.finalize()

        def tracked_run(st, args, outputs, lock=True, allow_nonzero=False, env=None):
            """Run a repo script that writes tracked result files; capture copies and restore originals."""
            saved = {}
            for rel in outputs:
                p = repo / rel
                saved[rel] = p.read_bytes() if p.is_file() else None
                if p.exists():
                    p.unlink()
            try:
                res = self.run(st, args, cwd=repo, env_extra=env or stage_env({}), lock=lock,
                               allow_nonzero=allow_nonzero)
            finally:
                copies = {}
                for rel, original in saved.items():
                    p = repo / rel
                    if p.is_file():
                        copies[rel] = p.read_bytes()
                        self._artifact(key, Path(rel).name).write_bytes(copies[rel])
                    else:
                        copies[rel] = None
                    if original is None:
                        if p.exists():
                            p.unlink()
                    else:
                        p.write_bytes(original)
            return res, copies

        # --- oracle parity
        st = self.new_stage(key, f"{key}.gpu.parity", "Dory2 oracle parity (manifest) 56/60 & 2540/2613", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            elif not (repo / "tests/verify_dory2.sh").is_file():
                st.skip("tests/verify_dory2.sh not present")
            else:
                res, copies = tracked_run(st, ["bash", "tests/verify_dory2.sh", "parity"],
                                          ["bench/results/dory2_m2_parity.json"], allow_nonzero=True)
                data = None
                raw = copies.get("bench/results/dory2_m2_parity.json")
                if raw:
                    try:
                        data = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        data = None
                obs = {"exact_prompts": None, "total_prompts": None, "token_matches": None, "token_total": None}
                if isinstance(data, dict):
                    configs = data.get("configs", {})
                    tm = tt = 0
                    ok_cfg = True
                    for cfg, c in configs.items():
                        if not isinstance(c, dict):
                            ok_cfg = False
                            continue
                        tm += int(c.get("token_matches", 0))
                        tt += int(c.get("token_total", 0))
                        obs[f"exact_{cfg}"] = c.get("exact_prompts")
                        obs[f"total_{cfg}"] = len(c.get("prompts", [])) if isinstance(c.get("prompts"), list) else None
                    obs.update({
                        "exact_prompts": data.get("exact_prompts"),
                        "total_prompts": data.get("total_prompts"),
                        "token_matches": tm if ok_cfg else None,
                        "token_total": tt if ok_cfg else None,
                    })
                self._apply_gate(st, self.rules("B.parity"), obs)
        st.finalize()

        # --- server e2e
        st = self.new_stage(key, f"{key}.gpu.server_e2e", "Dory2 live server e2e", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"llama-blood-server unavailable: {bin_reason}")
            elif not (repo / "tests/verify_dory2.sh").is_file():
                st.skip("tests/verify_dory2.sh not present")
            else:
                res, copies = tracked_run(st, ["bash", "tests/verify_dory2.sh", "server"],
                                          ["bench/results/dory2_server_e2e.json"])
                data = None
                raw = copies.get("bench/results/dory2_server_e2e.json")
                if raw:
                    try:
                        data = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        data = None
                obs = {k: None for k in ("status", "architecture", "loops", "kv_mode", "kv_quant", "kv_bytes",
                                         "anthropic_text", "anthropic_ok", "reasoning_ok", "coding_exec_ok",
                                         "prefix_cache_hits")}
                if isinstance(data, dict):
                    health = data.get("health_initial") or data.get("health_after") or {}
                    if isinstance(health, dict):
                        obs.update({
                            "status": health.get("status"),
                            "architecture": health.get("architecture"),
                            "loops": health.get("loops"),
                            "kv_mode": health.get("kv_mode"),
                            "kv_quant": health.get("kv_quant"),
                            "kv_bytes": health.get("kv_bytes"),
                        })
                    obs.update({
                        "anthropic_text": data.get("anthropic_text"),
                        "anthropic_ok": data.get("anthropic_ok"),
                        "reasoning_ok": data.get("reasoning_ok"),
                        "coding_exec_ok": data.get("coding_exec_ok"),
                        "prefix_cache_hits": data.get("prefix_cache_hits"),
                    })
                self._apply_gate(st, self.rules("B.server_e2e"), obs)
        st.finalize()

        # --- extra HTTP API surface on the live server (/v1/health, completions, responses)
        st = self.new_stage(key, f"{key}.gpu.server_api", "Live server API surface (/v1/health, completions, responses)", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"llama-blood-server unavailable: {bin_reason}")
            elif not SERVER_E2E.is_file():
                st.skip("scripts/server_e2e.py helper not present")
            else:
                cfg = self.thresholds.get("B", {}).get("server_api", {})
                port = self._validate_port(self.port("B"))
                artifact = self._artifact(key, "server_api.json")
                res = self.run(st, [sys.executable, str(SERVER_E2E), "--backend", "b",
                                    "--server", str(repo / "llama-blood-server"),
                                    "--model", self.models["b_dory2"], "--cwd", str(repo),
                                    "--port", str(port), "--ctx", str(cfg.get("ctx", 4096)),
                                    "--out", str(artifact), "--log-dir", str(artifact.parent)],
                               cwd=repo, lock=True)
                st.add_check("output contains 'SERVER_E2E_B PASS'",
                             "SERVER_E2E_B PASS" in (res.stdout + res.stderr), "")
                passed = None
                if artifact.is_file():
                    try:
                        passed = json.loads(artifact.read_text(encoding="utf-8")).get("passed")
                    except (OSError, ValueError):
                        passed = None
                self._apply_gate(st, self.rules("B.server_api"), {"passed": passed})
        st.finalize()

        # --- m4 benchmarks
        st = self.new_stage(key, f"{key}.gpu.m4", "Dory2 m4 loops/agents benchmarks", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            elif not (repo / "tests/verify_dory2.sh").is_file():
                st.skip("tests/verify_dory2.sh not present")
            else:
                outputs = ["bench/results/dory2_m4_ab.json", "bench/results/dory2_m4_speculative.json",
                           "bench/results/dory2_m4_agents.json"]
                res, copies = tracked_run(st, ["bash", "tests/verify_dory2.sh", "m4"], outputs)

                def load(rel):
                    raw = copies.get(rel)
                    if not raw:
                        return None
                    try:
                        return json.loads(raw.decode("utf-8"))
                    except ValueError:
                        return None

                ab = load("bench/results/dory2_m4_ab.json")
                ag = load("bench/results/dory2_m4_agents.json")
                obs = {k: None for k in (
                    "loops1_persist_tok_s", "loops4_persist_tok_s", "all_exact", "rss_mib",
                    "agents8_k1_tok_s", "agents8_k4_tok_s", "agents_parity_a1_exact",
                    "agents_parity_a4_exact", "agents_a1_match", "agents_a1_total",
                    "agents_a4_match", "agents_a4_total")}
                rss_vals = []
                if isinstance(ab, list):
                    p1 = [r.get("tg_tps") for r in ab if isinstance(r, dict) and r.get("loops") == 1
                          and r.get("variant") == "persist" and isinstance(r.get("tg_tps"), (int, float))]
                    p4 = [r.get("tg_tps") for r in ab if isinstance(r, dict) and r.get("loops") == 4
                          and r.get("variant") == "persist" and isinstance(r.get("tg_tps"), (int, float))]
                    rss_vals += [r.get("rss_mib") for r in ab if isinstance(r, dict) and isinstance(r.get("rss_mib"), (int, float))]
                    obs.update({
                        "loops1_persist_tok_s": max(p1) if p1 else None,
                        "loops4_persist_tok_s": max(p4) if p4 else None,
                        "all_exact": bool(ab) and all(bool(r.get("exact")) for r in ab if isinstance(r, dict)),
                    })
                if isinstance(ag, dict):
                    scaling = ag.get("scaling", [])
                    if isinstance(scaling, list):
                        k1 = [r.get("agg_tps") for r in scaling if isinstance(r, dict) and r.get("agents") == 8
                              and r.get("loops") == 1 and isinstance(r.get("agg_tps"), (int, float))]
                        k4 = [r.get("agg_tps") for r in scaling if isinstance(r, dict) and r.get("agents") == 8
                              and r.get("loops") == 4 and isinstance(r.get("agg_tps"), (int, float))]
                        rss_vals += [r.get("rss_mib") for r in scaling if isinstance(r, dict) and isinstance(r.get("rss_mib"), (int, float))]
                        obs["agents8_k1_tok_s"] = max(k1) if k1 else None
                        obs["agents8_k4_tok_s"] = max(k4) if k4 else None
                    parity = ag.get("parity", {})
                    if isinstance(parity, dict):
                        obs["agents_parity_a1_exact"] = parity.get("a1_exact")
                        obs["agents_parity_a4_exact"] = parity.get("a4_exact")

                        def split_match(val):
                            m = re.match(r"\s*(\d+)\s*/\s*(\d+)\s*", str(val or ""))
                            return (int(m.group(1)), int(m.group(2))) if m else (None, None)

                        a1m, a1t = split_match(parity.get("a1_match"))
                        a4m, a4t = split_match(parity.get("a4_match"))
                        obs.update({"agents_a1_match": a1m, "agents_a1_total": a1t,
                                    "agents_a4_match": a4m, "agents_a4_total": a4t})
                obs["rss_mib"] = max(rss_vals) if rss_vals else None
                self._apply_gate(st, self.rules("B.m4"), obs)
        st.finalize()

        # --- kv ablation
        st = self.new_stage(key, f"{key}.gpu.kv", "Dory2 KV quant/NIAH/cache ablation", "gpu")
        if self._gpu_stage_ready(key, st, ("b_dory2",)):
            if not bin_ok:
                st.skip(f"bcpp unavailable: {bin_reason}")
            elif not (repo / "tests/verify_dory2.sh").is_file():
                st.skip("tests/verify_dory2.sh not present")
            else:
                res, copies = tracked_run(st, ["bash", "tests/verify_dory2.sh", "kv"],
                                          ["bench/results/dory2_m3_kv_ablation.json"])
                raw = copies.get("bench/results/dory2_m3_kv_ablation.json")
                data = None
                if raw:
                    try:
                        data = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        data = None
                obs = {k: None for k in (
                    "cosine_min_fp16", "cosine_min_q8_0", "cosine_min_turbo3", "cosine_min_turbo3_box",
                    "top1_all", "tok_match_all", "ssd_warm_exact", "ssd_healed_exact", "ssd_modes",
                    "niah_all_found", "capacity_all_found", "capacity_131072_found",
                    "capacity_262144_found", "kv_mib_131072", "kv_mib_262144")}
                if isinstance(data, dict):
                    cos = data.get("cosine_sim", [])
                    if isinstance(cos, list) and cos:
                        modes: dict[str, list[float]] = {}
                        for row in cos:
                            if isinstance(row, dict) and isinstance(row.get("cosine_sim"), (int, float)):
                                modes.setdefault(str(row.get("mode")), []).append(float(row["cosine_sim"]))
                        for mode, vals in modes.items():
                            obs[f"cosine_min_{mode}"] = min(vals) if vals else None
                        obs["top1_all"] = all(bool(r.get("top1_match")) for r in cos if isinstance(r, dict))
                        obs["tok_match_all"] = all(r.get("tok_match") == r.get("n_tok") for r in cos if isinstance(r, dict))
                    ssd = data.get("ssd_cache", {})
                    if isinstance(ssd, dict):
                        obs["ssd_warm_exact"] = ssd.get("warm_exact")
                        obs["ssd_healed_exact"] = ssd.get("healed_exact")
                        obs["ssd_modes"] = (normalize_mode(ssd.get("dir_mode")) + "/" +
                                            normalize_mode(ssd.get("file_mode")))
                    niah = data.get("niah_ablation", [])
                    if isinstance(niah, list) and niah:
                        obs["niah_all_found"] = all(bool(r.get("found")) for r in niah if isinstance(r, dict))
                    caps = data.get("capacity_proofs", [])
                    if isinstance(caps, list) and caps:
                        obs["capacity_all_found"] = all(bool(r.get("found")) for r in caps if isinstance(r, dict))
                        for row in caps:
                            if isinstance(row, dict) and "ctx_capacity" in row:
                                ctx = row.get("ctx_capacity")
                                obs[f"capacity_{ctx}_found"] = row.get("found")
                                obs[f"kv_mib_{ctx}"] = row.get("kv_mib")
                self._apply_gate(st, self.rules("B.kv"), obs)
        st.finalize()

    # -- GPU gates: C -------------------------------------------------------
    def _run_gpu_c(self) -> None:
        key = "C"
        self._gpu_preflight(key)
        repo = self.repo_dirs.get(key)
        if repo is None:
            return
        py = None
        build_ok = False
        if self.gpu_ready.get(key):
            py = self._ensure_c_python(key, "gpu")
            build_ok = self._ensure_c_build(key, "gpu", force=False)
        # link weights into gitignored clone/models if a model is configured
        st = self.new_stage(key, f"{key}.gpu.model_link", "Expose configured weights to repo-local path", "gpu")
        model = self.models.get("c_weights")
        if not model or not Path(model).is_file():
            st.skip("C weights not configured or missing")
        elif not build_ok and self.gpu_ready.get(key):
            st.skip("native build unavailable")
        else:
            link = repo / "models" / "neutrino-2-mac.weights"
            try:
                if not link.exists():
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(Path(model).resolve())
                    st.note("created symlink clone/models/neutrino-2-mac.weights -> <MODEL:c_weights>")
                st.add_check("weights path available", link.exists(), "models/neutrino-2-mac.weights")
            except OSError as exc:
                st.add_check("weights symlink", False, str(exc))
        st.finalize()

        lib_path = repo / "build" / "libneutrino_ffi.so"
        c_env = {}
        if model:
            c_env["NEUTRINO_WEIGHTS"] = model
        c_env["NEUTRINO_LIB"] = str(lib_path)

        def ready(stage, models_needed=("c_weights",)):
            if not self._gpu_stage_ready(key, stage, models_needed):
                return False
            if not build_ok:
                stage.skip("native build unavailable (run offline or provide build artifacts)")
                return False
            if not py:
                stage.skip("C Python environment unavailable")
                return False
            return True

        st = self.new_stage(key, f"{key}.gpu.test_parity", "Real-weight CPU vs Vulkan parity gate", "gpu")
        if ready(st):
            res = self.run(st, [py, "tests/test_parity.py"], cwd=repo, env_extra=c_env, lock=True,
                           timeout=max(self.opts.timeout, 1800))
            text = res.stdout + "\n" + res.stderr
            passed = "PARITY GATE PASSED" in text
            st.add_check("output contains 'PARITY GATE PASSED'", passed, self.redactor.apply(tail_text(text, 300)))
            self._apply_gate(st, self.rules("C.parity"), {"passed": passed})
        st.finalize()

        st = self.new_stage(key, f"{key}.gpu.test_vulkan", "Vulkan kernel parity (test_vulkan)", "gpu")
        if ready(st):
            self.run(st, ["./build/test_vulkan", model], cwd=repo, env_extra=c_env, lock=True,
                     timeout=max(self.opts.timeout, 1800))
        st.finalize()

        st = self.new_stage(key, f"{key}.gpu.test_graph", "Graph parity (test_graph)", "gpu")
        if ready(st):
            res = self.run(st, ["./build/test_graph", model], cwd=repo, env_extra=c_env, lock=True,
                           timeout=max(self.opts.timeout, 1800))
            text = res.stdout + "\n" + res.stderr
            passed = "GRAPH PARITY PASS" in text
            st.add_check("output contains 'GRAPH PARITY PASS'", passed, self.redactor.apply(tail_text(text, 300)))
            self._apply_gate(st, self.rules("C.graph_parity"), {"passed": passed})
        st.finalize()

        bench_cfg = self.thresholds.get("C", {}).get("bench_graph", {})
        for ctx_key in sorted(bench_cfg, key=lambda x: int(x)):
            cfg = bench_cfg[ctx_key]
            st = self.new_stage(key, f"{key}.gpu.bench_graph_{ctx_key}", f"Graph decode at ctx {ctx_key}", "gpu")
            if ready(st):
                args = ["./build/bench_graph", str(int(ctx_key)), str(int(cfg.get("nfill", 0))),
                        str(int(cfg.get("ndec", 1))), str(int(cfg.get("start", 0)))]
                res = self.run(st, args, cwd=repo, env_extra=c_env, lock=True,
                               timeout=max(self.opts.timeout, 1800))
                obs = parse_bench_graph(res.stdout + "\n" + res.stderr)
                rules = {
                    "decode_tok_s": {"min": cfg["min_decode_tok_s"]},
                    "rss_mib": {"max": cfg.get("max_rss_mib", 10240.0)},
                }
                self._apply_gate(st, rules, {"decode_tok_s": obs.get("decode_tok_s"),
                                             "rss_mib": obs.get("rss_mib")})
            st.finalize()

        st = self.new_stage(key, f"{key}.gpu.bench_prefill_1k", "1K prefill/decode benchmark", "gpu")
        if ready(st):
            prompt = "The quick brown fox jumps over the lazy dog. " * 82
            args = [py, "tools/neutrino.py", "bench", "--backend", "vulkan",
                    "--weights", model, "--lib", str(lib_path), "--ctx", "2048",
                    "--max-tokens", "8", "--no-thinking", prompt]
            res = self.run(st, args, cwd=repo, env_extra=c_env, lock=True,
                           timeout=max(self.opts.timeout, 1800))
            obs = parse_prefill_bench(res.stdout + "\n" + res.stderr)
            self._apply_gate(st, self.rules("C.prefill_1k"),
                             {"prefill_tok_s": obs.get("prefill_tok_s"),
                              "decode_tok_s": obs.get("decode_tok_s")})
        st.finalize()

        st = self.new_stage(key, f"{key}.gpu.needle", "8K needle-in-a-haystack exact recall", "gpu")
        if ready(st):
            ncfg = self.thresholds.get("C", {}).get("needle", {})
            expected = str(ncfg.get("expected", "739184"))
            args = [py, "scripts/needle_test.py", "--backend", "vulkan",
                    "--ctx", str(ncfg.get("ctx", 12288)), "--threads", str(ncfg.get("threads", 4)),
                    "--fillers", str(ncfg.get("fillers", 420))]
            res = self.run(st, args, cwd=repo, env_extra=c_env, lock=True,
                           timeout=max(self.opts.timeout, 1800))
            text = res.stdout + "\n" + res.stderr
            found = expected in text
            pass_flag = "pass=True" in text
            self._apply_gate(st, self.rules("C.needle"), {"found": found, "pass": pass_flag})
        st.finalize()

        st = self.new_stage(key, f"{key}.gpu.server_e2e", "Live Vulkan server e2e (port 18099)", "gpu")
        if ready(st):
            if not SERVER_E2E.is_file():
                st.skip("scripts/server_e2e.py helper not present")
            else:
                scfg = self.thresholds.get("C", {}).get("server_e2e", {})
                port = self._validate_port(self.port("C"))
                artifact = self._artifact(key, "server_e2e.json")
                res = self.run(st, [sys.executable, str(SERVER_E2E), "--backend", "c",
                                    "--python", py, "--clone", str(repo),
                                    "--weights", model, "--lib", str(lib_path),
                                    "--port", str(port), "--ctx", str(scfg.get("ctx", 8192)),
                                    "--threads", str(scfg.get("threads", 2)),
                                    "--out", str(artifact), "--log-dir", str(artifact.parent)],
                               cwd=repo, env_extra=c_env, lock=True)
                st.add_check("output contains 'SERVER_E2E_C PASS'",
                             "SERVER_E2E_C PASS" in (res.stdout + res.stderr), "")
                passed = None
                if artifact.is_file():
                    try:
                        passed = json.loads(artifact.read_text(encoding="utf-8")).get("passed")
                    except (OSError, ValueError):
                        passed = None
                self._apply_gate(st, self.rules("C.server_e2e"), {"passed": passed})
        st.finalize()

    def run_gpu(self, key: str) -> None:
        if key == "A":
            self._run_gpu_a()
        elif key == "B":
            self._run_gpu_b()
        else:
            self._run_gpu_c()

    # -- orchestration / report --------------------------------------------
    def run_repo(self, key: str) -> None:
        setup = self.prepare_repo(key)
        if setup.status != PASS:
            return
        if self.opts.stage in ("check", "offline", "all"):
            self.run_static(key)
        if self.opts.stage in ("offline", "all"):
            self.run_offline(key)
        if self.opts.stage in ("gpu", "all"):
            self.run_gpu(key)

    def finalize(self) -> dict:
        if self.opts.require_gpu:
            for key in self.opts.repos:
                for st in self.stages[key]:
                    if st.stage == "gpu" and st.status == SKIP:
                        st.status = FAIL
                        st.reason = "required GPU stage skipped: " + (st.reason or "skipped")
        for key in self.opts.repos:
            for st in self.stages[key]:
                if not st.status:
                    st.finalize()
        all_counts = {PASS: 0, FAIL: 0, SKIP: 0}
        total = 0
        repos_out = {}
        for key in self.opts.repos:
            stages = [st.to_dict() for st in self.stages[key]]
            counts = count_statuses(stages)
            for k in all_counts:
                all_counts[k] += counts[k]
            total += len(stages)
            meta = self.repo_meta.get(key, {"name": REPOS[key]["name"]})
            repos_out[key] = {
                "name": meta.get("name", REPOS[key]["name"]),
                "title": REPOS[key]["title"],
                "source": meta.get("source"),
                "path": meta.get("path"),
                "commit": meta.get("commit"),
                "branch": meta.get("branch"),
                "source_dirty": meta.get("source_dirty"),
                "mode": meta.get("mode", "no-clone" if self.opts.no_clone else "clean-clone"),
                "status": summarize_status(counts, len(stages)),
                "summary": counts,
                "stages": stages,
            }
        models_out = {}
        for mk, path in sorted(self.models.items()):
            models_out[mk] = {
                "configured": bool(path),
                "exists": bool(path and Path(path).is_file()),
                "name": Path(path).name if path else None,
            }
        finished = utc_now()
        report = {
            "schema": 1,
            "harness": {
                "name": "runtime-harness",
                "version": HARNESS_VERSION,
                "stage": self.opts.stage,
                "started_at": self.started_iso,
                "finished_at": finished,
                "duration_s": round(time.monotonic() - self._started, 3),
            },
            "options": {
                "root": self.redactor.apply(str(self.root)),
                "workdir": self.redactor.apply(str(self.workdir)),
                "no_clone": self.opts.no_clone,
                "repo_filter": list(self.opts.repos),
                "gpu_lock": self.redactor.apply(str(self.gpu_lock)),
                "require_gpu": self.opts.require_gpu,
                "timeout_s": self.opts.timeout,
                "jobs": self.opts.jobs,
                "python": self.redactor.apply(self.python),
                "blood": self.redactor.apply(self.blood_path) if self.blood_path else None,
                "c_python": self.redactor.apply(self.c_python) if self.c_python else None,
                "models": models_out,
                "oracles": {k: (Path(v).name if v else None) for k, v in self.oracles.items()},
            },
            "summary": {
                "status": summarize_status(all_counts, total),
                "PASS": all_counts[PASS],
                "FAIL": all_counts[FAIL],
                "SKIP": all_counts[SKIP],
                "stages": total,
            },
            "repos": repos_out,
            "thresholds": self.thresholds,
        }
        return report


def sanitize_report(report: dict, redactor: Redactor) -> tuple[str, str]:
    json_text = json.dumps(report, indent=2) + "\n"
    json_text = redactor.apply(json_text)
    md_text = redactor.apply(render_markdown(report))
    return json_text, md_text


# ---------------------------------------------------------------------------
# Hidden measurement helper
# ---------------------------------------------------------------------------

def cmd_measure(argv) -> int:
    ap = argparse.ArgumentParser(prog="harness.py _measure")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--stdout", required=True)
    ap.add_argument("--stderr", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    ns = ap.parse_args(argv)
    cmd = ns.cmd[1:] if ns.cmd and ns.cmd[0] == "--" else ns.cmd
    if not cmd:
        print("missing command after --", file=sys.stderr)
        return 2
    Path(ns.stdout).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.stderr).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    peak_rss = 0
    peak_anon = 0
    rc = 1
    with open(ns.stdout, "wb") as so, open(ns.stderr, "wb") as se:
        proc = subprocess.Popen(cmd, stdout=so, stderr=se)
        while proc.poll() is None:
            try:
                status_text = Path(f"/proc/{proc.pid}/status").read_text(encoding="utf-8")
                m = re.search(r"^VmHWM:\s+(\d+)", status_text, re.M)
                if m:
                    peak_rss = max(peak_rss, int(m.group(1)))
            except (OSError, ValueError):
                pass
            try:
                roll = Path(f"/proc/{proc.pid}/smaps_rollup").read_text(encoding="utf-8")
                m2 = re.search(r"^Anonymous:\s+(\d+)", roll, re.M)
                if m2:
                    peak_anon = max(peak_anon, int(m2.group(1)))
            except (OSError, ValueError):
                pass
            time.sleep(0.005)
        rc = proc.wait()
    wall = round(time.monotonic() - t0, 4)
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        peak_rss = max(peak_rss, int(ru.ru_maxrss))
    except Exception:  # noqa: BLE001
        pass
    metrics = {
        "returncode": rc,
        "wall_s": wall,
        "peak_rss_kb": peak_rss or None,
        "peak_anon_kb": peak_anon or None,
    }
    Path(ns.metrics).parent.mkdir(parents=True, exist_ok=True)
    Path(ns.metrics).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return rc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Verification/benchmark harness for llama-blood-lfm3, llama-blood-dory2 and neutrino-linux.")
    ap.add_argument("stage", nargs="?", default="offline", choices=["check", "offline", "gpu", "all"],
                    help="check=static, offline=check+builds/tests (default), gpu=weights/GPU gates, all=both")
    ap.add_argument("--root", default=str(default_root()),
                    help="directory containing the three product repos (default: parent of harness dir or HARNESS_ROOT)")
    ap.add_argument("--workdir", default=str(default_workdir()),
                    help="scratch/clone/artifact directory (default: /tmp/opencode/runtime-harness or HARNESS_WORKDIR)")
    ap.add_argument("--json", dest="json_path", default=None, help="JSON report output path")
    ap.add_argument("--md", dest="md_path", default=None, help="Markdown report output path")
    ap.add_argument("--no-clone", action="store_true",
                    help="run in the source repos instead of clean clones (never resets/cleans source repos)")
    ap.add_argument("--gpu-lock", default=str(default_gpu_lock()),
                    help="flock file serializing all GPU processes (default: /tmp/opencode/lfm3-gpu.lock)")
    ap.add_argument("--models-dir", default=os.environ.get("MODELS_DIR") or os.environ.get("HARNESS_MODELS_DIR"),
                    help="directory with model weights in conventional relative paths")
    ap.add_argument("--timeout", type=int, default=int(os.environ.get("HARNESS_TIMEOUT", "1800")),
                    help="per-command timeout in seconds (default 1800)")
    ap.add_argument("--repo", nargs="+", action="extend", choices=list(REPO_KEYS), default=None,
                    help="restrict to repos (A, B, C)")
    ap.add_argument("--require-gpu", action="store_true", help="turn any GPU-stage SKIP into FAIL")
    ap.add_argument("--blood", default=os.environ.get("BLOOD_BIN"), help="path to blood compiler (env BLOOD_BIN)")
    ap.add_argument("--llama-tokenize", default=os.environ.get("LLAMA_TOKENIZE"),
                    help="reference llama-tokenize binary for B tokenizer gate (env LLAMA_TOKENIZE)")
    ap.add_argument("--c-python", default=os.environ.get("C_PY"),
                    help="Python interpreter with numpy/jinja2/tokenizers for C (env C_PY)")
    ap.add_argument("--c-venv", default=os.environ.get("C_VENV"),
                    help="external C venv directory to use/create if needed (env C_VENV)")
    ap.add_argument("--vulkan-include", default=os.environ.get("NEUTRINO_VULKAN_INCLUDE"),
                    help="Vulkan headers include dir (env NEUTRINO_VULKAN_INCLUDE)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("HARNESS_JOBS", str(min(os.cpu_count() or 4, 4)))),
                    help="parallel build jobs (default min(nproc, 4))")
    ap.add_argument("--lock-wait", type=int, default=None, help="flock wait seconds (default from thresholds)")
    ap.add_argument("--min-avail-mb", type=int, default=None, help="override GPU preflight available-memory floor (MiB)")
    ap.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS), help="thresholds.json path")
    # model / oracle flags
    ap.add_argument("--a-official", default=None, help="A official LFM3 GGUF path")
    ap.add_argument("--a-cyber", default=None, help="A Cyber LFM3 GGUF path")
    ap.add_argument("--a-d1", default=None, help="A d1-2B GGUF path")
    ap.add_argument("--b-model", default=None, help="B Dory2 GGUF path")
    ap.add_argument("--c-weights", default=None, help="C neutrino weights path")
    ap.add_argument("--oracle-official", default=None, help="A official parity oracle JSON")
    ap.add_argument("--oracle-cyber", default=None, help="A Cyber parity oracle JSON")
    # source/ref overrides for public heads or alternate local checkouts
    ap.add_argument("--a-repo", default=os.environ.get("A_REPO_DIR"), help="A source repo path (env A_REPO_DIR)")
    ap.add_argument("--b-repo", default=os.environ.get("B_REPO_DIR"), help="B source repo path (env B_REPO_DIR)")
    ap.add_argument("--c-repo", default=os.environ.get("C_REPO_DIR"), help="C source repo path (env C_REPO_DIR)")
    ap.add_argument("--a-ref", default=os.environ.get("A_REF"),
                    help="A ref/commit to test (default: source public origin/HEAD)")
    ap.add_argument("--b-ref", default=os.environ.get("B_REF"),
                    help="B ref/commit to test (default: source public origin/HEAD)")
    ap.add_argument("--c-ref", default=os.environ.get("C_REF"),
                    help="C ref/commit to test (default: source public origin/HEAD)")
    ap.add_argument("--fetch", dest="fetch_source", action="store_true",
                    default=os.environ.get("HARNESS_FETCH", "") in ("1", "true", "yes"),
                    help="run git fetch origin in each source repo before resolving its public ref")
    return ap


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_measure":
        return cmd_measure(argv[1:])
    ap = build_parser()
    args = ap.parse_args(argv)
    thresholds = load_thresholds(Path(args.thresholds))
    workdir = Path(args.workdir).expanduser()
    opts = Options(
        stage=args.stage,
        root=Path(args.root).expanduser(),
        workdir=workdir,
        json_path=Path(args.json_path).expanduser() if args.json_path else None,
        md_path=Path(args.md_path).expanduser() if args.md_path else None,
        no_clone=args.no_clone,
        gpu_lock=Path(args.gpu_lock).expanduser(),
        models_dir=Path(args.models_dir).expanduser() if args.models_dir else None,
        timeout=args.timeout,
        repos=list(dict.fromkeys(args.repo)) if args.repo else list(REPO_KEYS),
        require_gpu=args.require_gpu,
        blood=args.blood,
        llama_tokenize=args.llama_tokenize,
        c_python=args.c_python,
        c_venv=Path(args.c_venv).expanduser() if args.c_venv else None,
        vulkan_include=args.vulkan_include,
        jobs=args.jobs,
        lock_wait=args.lock_wait if args.lock_wait is not None else int(
            thresholds.get("gpu", {}).get("lock_wait_s", 7200)),
        min_avail_mb=args.min_avail_mb,
        models={},
        oracles={"official": args.oracle_official, "cyber": args.oracle_cyber},
        thresholds_path=Path(args.thresholds),
        repo_sources={k: v for k, v in (("A", args.a_repo), ("B", args.b_repo), ("C", args.c_repo)) if v},
        repo_refs={k: v for k, v in (("A", args.a_ref), ("B", args.b_ref), ("C", args.c_ref)) if v},
        fetch_source=args.fetch_source,
    )
    for spec in MODEL_SPECS.values():
        setattr(opts, spec["flag"], getattr(args, spec["flag"], None))
    opts.models = resolve_models(opts)
    harness = Harness(opts, thresholds)
    for key in opts.repos:
        harness.run_repo(key)
    report = harness.finalize()
    json_text, md_text = sanitize_report(report, harness.redactor)

    json_path = opts.json_path or (workdir / "reports" / f"report-{opts.stage}.json")
    md_path = opts.md_path or (workdir / "reports" / f"report-{opts.stage}.md")
    json_path = Path(json_path) if json_path.is_absolute() else (Path.cwd() / json_path)
    md_path = Path(md_path) if md_path.is_absolute() else (Path.cwd() / md_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    summary = report["summary"]
    print(f"runtime-harness v{HARNESS_VERSION} stage={opts.stage} status={summary['status']} "
          f"PASS={summary['PASS']} FAIL={summary['FAIL']} SKIP={summary['SKIP']}")
    for key in opts.repos:
        r = report["repos"][key]
        print(f"  {key} {r['name']}: {r['status']} "
              f"(PASS {r['summary']['PASS']}, FAIL {r['summary']['FAIL']}, SKIP {r['summary']['SKIP']}) "
              f"commit={r.get('commit') or '-'}")
        for st in r["stages"]:
            if st["status"] != PASS:
                reason = f" — {st['reason']}" if st.get("reason") else ""
                print(f"    {st['status']} {st['id']}{reason}")
    print(f"report: {md_path}")
    print(f"report: {json_path}")
    print(f"logs:   {harness.logs_dir}")
    return 0 if summary["status"] != FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
