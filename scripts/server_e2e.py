#!/usr/bin/env python3
"""Live server end-to-end checks for runtime-harness (stdlib only).

Invoked by harness.py under the shared GPU flock so only one GPU process runs.
Backends:
  a  llama-blood-lfm3 llama-blood-server (port 18093, official + Cyber models)
  c  neutrino-linux tools/neutrino.py serve --backend vulkan (port 18099)

Never binds ports 8080 or 8090. All model paths come from arguments.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

FORBIDDEN_PORTS = {8080, 8090}
ALLOWED_PORTS = set(range(18091, 18100))


class Checker:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.checks.append({"name": name, "ok": ok, "detail": detail})
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    @property
    def passed(self) -> bool:
        return all(c["ok"] for c in self.checks) and bool(self.checks)


def request(port: int, method: str, path: str, obj=None, timeout: float = 120.0, raw: bool = False):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {}
    body = None
    if obj is not None:
        body = json.dumps(obj).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    data = resp.read()
    status = resp.status
    ctype = resp.getheader("Content-Type", "")
    conn.close()
    if raw:
        return status, ctype, data
    try:
        parsed = json.loads(data.decode("utf-8", "replace"))
    except ValueError:
        parsed = None
    return status, ctype, parsed, data


def sse_events(port: int, path: str, obj: dict, timeout: float = 300.0):
    """POST a streaming request and return (status, events, raw_lines, saw_done)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    conn.request("POST", path, body=json.dumps(obj).encode("utf-8"),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    status = resp.status
    raw_lines: list[str] = []
    events: list[dict] = []
    saw_done = False
    while True:
        line = resp.readline()
        if not line:
            break
        text = line.decode("utf-8", "replace").strip()
        if not text:
            continue
        raw_lines.append(text)
        if text.startswith("data:"):
            payload = text[5:].strip()
            if payload == "[DONE]":
                saw_done = True
                continue
            try:
                events.append(json.loads(payload))
            except ValueError:
                pass
    conn.close()
    return status, events, raw_lines, saw_done


def wait_health(port: int, proc: subprocess.Popen, timeout: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}")
        try:
            status, _, body, _ = request(port, "GET", "/health", timeout=5)
            if status == 200 and isinstance(body, dict):
                return body
            last = f"HTTP {status} {body!r}"
        except OSError as exc:
            last = str(exc)
        time.sleep(0.25)
    raise RuntimeError(f"server not healthy within {timeout}s: {last}")


class ServerProcess:
    def __init__(self, argv: list[str], cwd: str, log_path: Path):
        self.argv = argv
        self.cwd = cwd
        self.log_path = log_path
        self.log_file = None
        self.proc: subprocess.Popen | None = None

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            self.argv, cwd=self.cwd, stdout=self.log_file, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return self

    def __exit__(self, *exc):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if self.log_file is not None:
            self.log_file.close()
        return False


def validate_port(port: int) -> None:
    if port in FORBIDDEN_PORTS:
        raise SystemExit(f"refusing forbidden port {port} (never use 8080/8090)")
    if port not in ALLOWED_PORTS:
        raise SystemExit(f"port {port} is outside the reserved 18091-18099 range")


def run_a(args, ck: Checker, out: dict) -> None:
    prompt = "What is 2+2? Answer with the number."
    for label, model in (("official", args.official_model), ("cyber", args.cyber_model)):
        if not model or not Path(model).is_file():
            ck.check(f"a/{label}: model exists", False, "model not provided or missing")
            continue
        log = Path(args.log_dir) / f"server_a_{label}.log"
        argv = [args.server, model, "--port", str(args.port), "--ctx", str(args.ctx)]
        with ServerProcess(argv, args.cwd, log) as srv:
            try:
                health = wait_health(args.port, srv.proc, timeout=180)
            except Exception as exc:  # noqa: BLE001
                ck.check(f"a/{label}: server healthy", False, str(exc))
                continue
            ck.check(f"a/{label}: /health status ok", health.get("status") == "ok", repr(health.get("status")))
            ck.check(f"a/{label}: /health fields",
                     bool(health.get("architecture")) and bool(health.get("model"))
                     and health.get("ctx") == args.ctx and int(health.get("kv_bytes") or 0) > 0
                     and "prefix_cache_hits" in health and "prefix_cache_tokens" in health,
                     f"arch={health.get('architecture')} ctx={health.get('ctx')} kv_bytes={health.get('kv_bytes')}")
            status, _, models, _ = request(args.port, "GET", "/v1/models")
            ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
            ck.check(f"a/{label}: /v1/models", status == 200 and bool(ids), f"ids={ids}")

            chat_obj = {"model": "any", "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 8, "temperature": 0}
            status, _, body, raw = request(args.port, "POST", "/v1/chat/completions", chat_obj)
            content = ""
            if status == 200 and isinstance(body, dict):
                msg = body["choices"][0]["message"]
                content = msg.get("content") or ""
                ck.check(f"a/{label}: OpenAI nonstream", bool(content.strip()), f"content={content!r}")
                out.setdefault("openai", {})[label] = {
                    "content": content,
                    "reasoning_content": msg.get("reasoning_content", ""),
                    "usage": body.get("usage"),
                }
            else:
                ck.check(f"a/{label}: OpenAI nonstream", False, f"HTTP {status}")

            stream_obj = dict(chat_obj, stream=True)
            status, events, raw_lines, saw_done = sse_events(args.port, "/v1/chat/completions", stream_obj)
            stream_text = "".join(
                ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content", "")
                for ev in events if isinstance(ev, dict)
            )
            ck.check(f"a/{label}: OpenAI stream [DONE]", status == 200 and saw_done,
                     f"HTTP {status} events={len(events)} lines={len(raw_lines)}")
            ck.check(f"a/{label}: stream == nonstream", stream_text.strip() == content.strip(),
                     f"stream={stream_text!r} nonstream={content!r}")

            anth_obj = {"model": "any", "max_tokens": 8, "temperature": 0,
                        "messages": [{"role": "user", "content": prompt}]}
            status, _, abody, _ = request(args.port, "POST", "/v1/messages", anth_obj)
            atext = ""
            if status == 200 and isinstance(abody, dict):
                atext = "".join(b.get("text", "") for b in abody.get("content", []) if isinstance(b, dict))
            ck.check(f"a/{label}: Anthropic nonstream", status == 200 and bool(atext.strip()),
                     f"HTTP {status} text={atext!r}")

            hits_before = int(health.get("prefix_cache_hits") or 0)
            toks_before = int(health.get("prefix_cache_tokens") or 0)
            status2, _, body2, _ = request(args.port, "POST", "/v1/chat/completions", chat_obj)
            content2 = ""
            if status2 == 200 and isinstance(body2, dict):
                content2 = body2["choices"][0]["message"].get("content") or ""
            try:
                health2 = wait_health(args.port, srv.proc, timeout=30)
            except Exception:  # noqa: BLE001
                health2 = {}
            hits_after = int(health2.get("prefix_cache_hits") or 0)
            toks_after = int(health2.get("prefix_cache_tokens") or 0)
            ck.check(f"a/{label}: prefix cache hit increments",
                     hits_after > hits_before or toks_after > toks_before,
                     f"hits {hits_before}->{hits_after} tokens {toks_before}->{toks_after}")
            ck.check(f"a/{label}: repeated answer unchanged", content2.strip() == content.strip(),
                     f"{content2!r} vs {content!r}")

            # Informational CLI cross-check (not gated: template/formatting differs across CLIs).
            try:
                cli = subprocess.run(
                    [args.bcpp, "lfm3", model, "--prompt", prompt, "-n", "8",
                     "--ctx", str(args.ctx), "--json"],
                    cwd=args.cwd, capture_output=True, text=True, timeout=300,
                )
                cli_rows = [ln for ln in cli.stdout.splitlines() if ln.strip().startswith("{")]
                cli_json = json.loads(cli_rows[-1]) if cli_rows else {}
                out.setdefault("cli", {})[label] = {
                    "returncode": cli.returncode,
                    "tokens": len(cli_json.get("tokens", [])) if isinstance(cli_json, dict) else 0,
                    "content_equal": (
                        (cli_json.get("content") or "").strip() == content.strip()
                        if isinstance(cli_json, dict) and "content" in cli_json else None
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                out.setdefault("cli", {})[label] = {"error": str(exc)}


def run_c(args, ck: Checker, out: dict) -> None:
    prompt = "What is 2+2? Answer with the number."
    model_id = "neutrino-2"
    log = Path(args.log_dir) / "server_c.log"
    argv = [
        args.python, "tools/neutrino.py", "serve", "--backend", "vulkan",
        "--weights", args.weights, "--lib", args.lib,
        "--ctx", str(args.ctx), "--threads", str(args.threads),
        "--warmup", "--port", str(args.port),
    ]
    with ServerProcess(argv, args.clone, log) as srv:
        try:
            health = wait_health(args.port, srv.proc, timeout=300)
        except Exception as exc:  # noqa: BLE001
            ck.check("c: server healthy", False, str(exc))
            return
        ck.check("c: /health status ok", health.get("status") == "ok", repr(health.get("status")))
        ck.check("c: /health backend vulkan", health.get("backend") == "vulkan", repr(health.get("backend")))
        status, _, models, _ = request(args.port, "GET", "/v1/models")
        ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
        ck.check("c: /v1/models", status == 200 and model_id in ids, f"ids={ids}")

        chat_obj = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "none",
            "max_tokens": 8,
            "temperature": 0,
        }
        status, _, body, raw = request(args.port, "POST", "/v1/chat/completions", chat_obj, timeout=600)
        content = ""
        if status == 200 and isinstance(body, dict):
            content = body["choices"][0]["message"].get("content") or ""
            ck.check("c: OpenAI nonstream 2+2 -> 4", "4" in content, f"content={content!r}")
            out["first"] = {
                "content": content,
                "usage": body.get("usage"),
                "fermion_stats": body.get("fermion_stats"),
            }
        else:
            ck.check("c: OpenAI nonstream 2+2 -> 4", False, f"HTTP {status}")

        stream_obj = dict(chat_obj, stream=True, stream_options={"include_usage": True})
        status, events, raw_lines, saw_done = sse_events(args.port, "/v1/chat/completions", stream_obj, timeout=600)
        stream_text = "".join(
            ((ev.get("choices") or [{}])[0].get("delta") or {}).get("content", "")
            for ev in events if isinstance(ev, dict)
        )
        ck.check("c: OpenAI stream [DONE]", status == 200 and saw_done,
                 f"HTTP {status} events={len(events)} lines={len(raw_lines)}")
        ck.check("c: OpenAI stream contains 4", "4" in stream_text, f"stream={stream_text!r}")

        status, ctype, metrics_raw = request(args.port, "GET", "/metrics", raw=True)
        metrics_text = metrics_raw.decode("utf-8", "replace") if isinstance(metrics_raw, bytes) else ""
        ck.check("c: /metrics", status == 200 and "neutrino_requests_total" in metrics_text,
                 f"HTTP {status} content_type={ctype}")

        status2, _, body2, _ = request(args.port, "POST", "/v1/chat/completions", chat_obj, timeout=600)
        content2 = ""
        cached = None
        cache_source = None
        prefill_new = None
        if status2 == 200 and isinstance(body2, dict):
            content2 = body2["choices"][0]["message"].get("content") or ""
            usage = body2.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            stats = body2.get("fermion_stats") or {}
            cache_source = stats.get("cache_source")
            prefill_new = stats.get("prefill_new_tokens")
        out["repeat"] = {
            "content": content2,
            "cached_tokens": cached,
            "cache_source": cache_source,
            "prefill_new_tokens": prefill_new,
        }
        ck.check("c: repeated answer unchanged", content2.strip() == content.strip(),
                 f"{content2!r} vs {content!r}")
        ck.check("c: repeated prompt cache hit",
                 bool(cached) or (cache_source in ("prompt_state", "previous_turn"))
                 or (isinstance(prefill_new, int) and isinstance((out.get("first") or {}).get("usage"), dict)
                     and prefill_new < int((out["first"]["usage"].get("prompt_tokens") or 0))),
                 f"cached_tokens={cached} cache_source={cache_source} prefill_new={prefill_new}")


def _add_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["a", "c"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--server")
    ap.add_argument("--bcpp")
    ap.add_argument("--cwd")
    ap.add_argument("--official-model")
    ap.add_argument("--cyber-model")
    ap.add_argument("--python")
    ap.add_argument("--clone")
    ap.add_argument("--weights")
    ap.add_argument("--lib")
    return ap


def main(argv=None) -> int:
    ap = _add_args()
    args = ap.parse_args(argv)
    validate_port(args.port)
    ck = Checker()
    out: dict = {"backend": args.backend, "port": args.port}
    if not args.log_dir:
        args.log_dir = str(Path(args.out).parent)
    if args.backend == "a":
        missing = [n for n in ("server", "bcpp", "cwd", "official_model", "cyber_model") if not getattr(args, n)]
        if missing:
            print(f"missing required arguments for backend a: {missing}", file=sys.stderr)
            return 2
        run_a(args, ck, out)
        tag = "SERVER_E2E_A"
    else:
        missing = [n for n in ("python", "clone", "weights", "lib") if not getattr(args, n)]
        if missing:
            print(f"missing required arguments for backend c: {missing}", file=sys.stderr)
            return 2
        run_c(args, ck, out)
        tag = "SERVER_E2E_C"
    out["checks"] = ck.checks
    out["passed"] = ck.passed
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"{tag} {'PASS' if ck.passed else 'FAIL'}")
    return 0 if ck.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
