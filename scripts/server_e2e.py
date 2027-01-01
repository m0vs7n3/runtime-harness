#!/usr/bin/env python3
"""Live HTTP server end-to-end checks for runtime-harness (stdlib only).

Invoked by harness.py under the shared GPU flock so only one GPU process runs.
These are LIVE checks (real model weights/server); offline unit tests in
tests/test_server_e2e.py exercise the same parser/check logic against a local
fake HTTP server, not a real runtime.

Backends:
  a  llama-blood-lfm3 llama-blood-server (port 18093, official + Cyber models)
  b  llama-blood-dory2 llama-blood-server (port 18091, Dory2 model)
  c  neutrino-linux tools/neutrino.py serve --backend vulkan (port 18099)

Surface covered: /health, /v1/health alias, /v1/models, /v1/models/{id},
/v1/chat/completions, /v1/completions and /v1/responses (non-stream + SSE),
Anthropic /v1/messages (a/b), prefix-cache repeat, /metrics (c).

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

CHAT_PROMPT = "What is 2+2? Answer with the number."
COMPLETION_PROMPT = "The capital of France is"
RESPONSES_PROMPT = "What is 2+2? Answer with the number."


class Checker:
    def __init__(self) -> None:
        self.checks: list[dict] = []

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        ok = bool(ok)
        self.checks.append({"name": name, "ok": ok, "detail": str(detail)})
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    @property
    def passed(self) -> bool:
        return all(c["ok"] for c in self.checks) and bool(self.checks)


def _try_json(text: str):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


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
    parsed = _try_json(data.decode("utf-8", "replace"))
    return status, ctype, parsed, data


def sse_text(port: int, path: str, obj: dict, timeout: float = 300.0):
    """POST a streaming request and return (status, content_type, raw_text)."""
    status, ctype, data = request(port, "POST", path, obj, timeout=timeout, raw=True)
    return status, ctype, data.decode("utf-8", "replace")


def parse_sse(raw_text: str) -> list[dict]:
    """Parse SSE frames into {event, data, json}; supports named and data-only frames."""
    events: list[dict] = []
    cur_event = None
    cur_data: list[str] = []

    def flush() -> None:
        nonlocal cur_event, cur_data
        if cur_data:
            data = "\n".join(cur_data)
            events.append({"event": cur_event or "message", "data": data, "json": _try_json(data)})
        cur_event = None
        cur_data = []

    for raw_line in (raw_text or "").splitlines():
        line = raw_line.rstrip("\r")
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].lstrip(" "))
    flush()
    return events


def _event_type(ev: dict) -> str | None:
    j = ev.get("json")
    if isinstance(j, dict) and isinstance(j.get("type"), str):
        return j["type"]
    ev_name = ev.get("event")
    return ev_name if ev_name and ev_name != "message" else None


def summarize_chat_stream(events: list[dict]) -> dict:
    text: list[str] = []
    reasoning: list[str] = []
    finish = None
    done = False
    objects: set[str] = set()
    for ev in events:
        if ev["data"].strip() == "[DONE]":
            done = True
            continue
        j = ev["json"]
        if not isinstance(j, dict):
            continue
        if isinstance(j.get("object"), str):
            objects.add(j["object"])
        for ch in j.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta") or {}
            if isinstance(delta, dict):
                if isinstance(delta.get("content"), str):
                    text.append(delta["content"])
                if isinstance(delta.get("reasoning_content"), str):
                    reasoning.append(delta["reasoning_content"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return {
        "text": "".join(text), "reasoning": "".join(reasoning), "finish_reason": finish,
        "done": done, "objects": sorted(objects),
    }


def summarize_completions_stream(events: list[dict]) -> dict:
    text: list[str] = []
    finish = None
    done = False
    objects: set[str] = set()
    for ev in events:
        if ev["data"].strip() == "[DONE]":
            done = True
            continue
        j = ev["json"]
        if not isinstance(j, dict):
            continue
        if isinstance(j.get("object"), str):
            objects.add(j["object"])
        for ch in j.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            if isinstance(ch.get("text"), str):
                text.append(ch["text"])
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    return {"text": "".join(text), "finish_reason": finish, "done": done, "objects": sorted(objects)}


def responses_text(body) -> str:
    if not isinstance(body, dict):
        return ""
    top = body.get("output_text")
    if isinstance(top, str) and top:
        return top
    parts: list[str] = []
    for item in body.get("output") or []:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
    return "".join(parts)


def summarize_responses_stream(events: list[dict]) -> dict:
    types: list[str] = []
    deltas: list[str] = []
    terminal = None
    terminal_text = ""
    done = False
    seqs: list[int] = []
    for ev in events:
        if ev["data"].strip() == "[DONE]":
            done = True
            continue
        j = ev["json"]
        typ = _event_type(ev)
        if typ:
            types.append(typ)
        if isinstance(j, dict):
            if isinstance(j.get("sequence_number"), int):
                seqs.append(j["sequence_number"])
            if typ == "response.output_text.delta" and isinstance(j.get("delta"), str):
                deltas.append(j["delta"])
            if typ in ("response.completed", "response.incomplete"):
                terminal = typ
                if isinstance(j.get("response"), dict):
                    terminal_text = responses_text(j["response"])
    text = "".join(deltas)
    if not text and terminal_text:
        text = terminal_text
    seq_ok = (not seqs) or (seqs == sorted(seqs) and len(set(seqs)) == len(seqs))
    return {
        "text": text, "types": types, "terminal": terminal, "done": done,
        "sequence_numbers": seqs, "sequence_ok": seq_ok,
    }


def error_code(body) -> str | None:
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    if isinstance(err, dict):
        return err.get("code")
    return None


def check_health_alias(port: int, ck: Checker, health: dict, label: str, timeout: float = 30.0) -> dict:
    status, _, alias, raw = request(port, "GET", "/v1/health", timeout=timeout)
    ok = status == 200 and isinstance(alias, dict) and alias.get("status") == "ok"
    ck.check(f"{label}: GET /v1/health alias ok", ok, f"HTTP {status} status={alias.get('status') if isinstance(alias, dict) else None}")
    comparable = ("architecture", "backend", "model", "ctx", "context_window", "kv_bytes")
    mismatched = []
    if ok and isinstance(health, dict):
        for key in comparable:
            if key in health and key in alias and health[key] != alias[key]:
                mismatched.append(f"{key}: {health[key]!r} != {alias[key]!r}")
        ck.check(f"{label}: /v1/health matches /health", not mismatched, "; ".join(mismatched))
    return alias if isinstance(alias, dict) else {}


def check_openai_surface(port: int, ck: Checker, out: dict, label: str, model_id: str,
                         chat_extra: dict | None = None, responses_extra: dict | None = None,
                         chat_expect: str | None = None, timeout: float = 300.0) -> dict:
    """Check /v1/models/{id}, chat, completions and responses (non-stream + SSE)."""
    chat_extra = chat_extra or {}
    responses_extra = responses_extra or {}
    surface: dict = {}
    out[label] = surface

    # --- model lookup and unknown-model error envelope
    status, _, body, _ = request(port, "GET", f"/v1/models/{model_id}", timeout=timeout)
    ck.check(f"{label}: GET /v1/models/{{id}}", status == 200 and isinstance(body, dict) and body.get("id") == model_id,
             f"HTTP {status} id={body.get('id') if isinstance(body, dict) else None}")
    missing_id = "__harness_missing_model__"
    status, _, body, _ = request(port, "GET", f"/v1/models/{missing_id}", timeout=timeout)
    code = error_code(body)
    ck.check(f"{label}: unknown model 404 model_not_found",
             status == 404 and code == "model_not_found", f"HTTP {status} code={code}")

    # --- chat completions: non-stream + SSE
    chat_obj = {"model": model_id, "messages": [{"role": "user", "content": CHAT_PROMPT}],
                "max_tokens": 8, "temperature": 0, **chat_extra}
    status, _, body, raw = request(port, "POST", "/v1/chat/completions", chat_obj, timeout=timeout)
    content = ""
    reasoning = ""
    if status == 200 and isinstance(body, dict):
        msg = (body.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    ok = status == 200 and bool(content.strip()) and (chat_expect is None or chat_expect in content)
    ck.check(f"{label}: OpenAI chat nonstream", ok,
             f"HTTP {status} content={content!r}" + (f" want {chat_expect!r}" if chat_expect else ""))
    surface["chat_content"] = content
    surface["chat_reasoning"] = reasoning
    stream_obj = dict(chat_obj, stream=True)
    status, ctype, raw_text = sse_text(port, "/v1/chat/completions", stream_obj, timeout=timeout)
    cs = summarize_chat_stream(parse_sse(raw_text))
    ck.check(f"{label}: OpenAI chat stream [DONE]", status == 200 and cs["done"],
             f"HTTP {status} ctype={ctype} events={len(parse_sse(raw_text))}")
    ck.check(f"{label}: chat stream == nonstream", cs["text"].strip() == content.strip(),
             f"stream={cs['text']!r} nonstream={content!r}")
    surface["chat_stream_content"] = cs["text"]
    surface["chat_stream_finish"] = cs["finish_reason"]

    # --- legacy completions: non-stream + SSE
    comp_obj = {"model": model_id, "prompt": COMPLETION_PROMPT, "max_tokens": 8, "temperature": 0}
    status, _, body, raw = request(port, "POST", "/v1/completions", comp_obj, timeout=timeout)
    ctext = ""
    if status == 200 and isinstance(body, dict):
        ctext = ((body.get("choices") or [{}])[0].get("text") or "")
    comp_object = body.get("object") if isinstance(body, dict) else None
    ck.check(f"{label}: OpenAI completions nonstream",
             status == 200 and comp_object == "text_completion" and bool(ctext.strip()),
             f"HTTP {status} object={comp_object} text={ctext!r}")
    surface["completions_text"] = ctext
    stream_obj = dict(comp_obj, stream=True)
    status, ctype, raw_text = sse_text(port, "/v1/completions", stream_obj, timeout=timeout)
    comp_events = parse_sse(raw_text)
    csum = summarize_completions_stream(comp_events)
    ck.check(f"{label}: completions stream [DONE]", status == 200 and csum["done"],
             f"HTTP {status} ctype={ctype} events={len(comp_events)}")
    ck.check(f"{label}: completions stream object",
             bool(csum["objects"]) and set(csum["objects"]) == {"text_completion"},
             f"objects={csum['objects']}")
    ck.check(f"{label}: completions stream == nonstream", csum["text"].strip() == ctext.strip(),
             f"stream={csum['text']!r} nonstream={ctext!r}")
    surface["completions_stream_text"] = csum["text"]

    # --- Responses API: non-stream + named-event SSE (no [DONE])
    resp_obj = {"model": model_id, "input": RESPONSES_PROMPT,
                "max_output_tokens": 32, "temperature": 0, **responses_extra}
    status, _, body, raw = request(port, "POST", "/v1/responses", resp_obj, timeout=timeout)
    rtext = responses_text(body)
    rstatus = body.get("status") if isinstance(body, dict) else None
    robj = body.get("object") if isinstance(body, dict) else None
    ck.check(f"{label}: Responses nonstream",
             status == 200 and robj == "response" and rstatus in ("completed", "incomplete") and bool(rtext.strip()),
             f"HTTP {status} object={robj} status={rstatus} text={rtext!r}")
    surface["responses_text"] = rtext
    surface["responses_status"] = rstatus
    stream_obj = dict(resp_obj, stream=True)
    status, ctype, raw_text = sse_text(port, "/v1/responses", stream_obj, timeout=timeout)
    resp_events = parse_sse(raw_text)
    rsum = summarize_responses_stream(resp_events)
    ck.check(f"{label}: Responses SSE terminal event",
             status == 200 and rsum["terminal"] in ("response.completed", "response.incomplete"),
             f"HTTP {status} ctype={ctype} terminal={rsum['terminal']} events={len(resp_events)}")
    ck.check(f"{label}: Responses SSE has no [DONE] terminator", not rsum["done"],
             "data: [DONE] must not appear in Responses SSE")
    ck.check(f"{label}: Responses SSE named events",
             "response.created" in rsum["types"] and bool(rsum["types"]),
             f"types={sorted(set(rsum['types']))[:8]}")
    if rsum["sequence_numbers"]:
        ck.check(f"{label}: Responses SSE sequence_number monotonic", rsum["sequence_ok"],
                 f"seqs={rsum['sequence_numbers'][:12]}")
    ck.check(f"{label}: Responses stream == nonstream", rsum["text"].strip() == rtext.strip(),
             f"stream={rsum['text']!r} nonstream={rtext!r}")
    surface["responses_stream_text"] = rsum["text"]
    surface["responses_stream_terminal"] = rsum["terminal"]
    surface["responses_stream_types"] = sorted(set(rsum["types"]))
    return surface


def check_anthropic_nonstream(port: int, ck: Checker, out: dict, label: str, model_id: str,
                              timeout: float = 300.0) -> dict:
    anth_obj = {"model": model_id, "max_tokens": 8, "temperature": 0,
                "messages": [{"role": "user", "content": CHAT_PROMPT}]}
    status, _, abody, _ = request(port, "POST", "/v1/messages", anth_obj, timeout=timeout)
    atext = ""
    if status == 200 and isinstance(abody, dict):
        atext = "".join(b.get("text", "") for b in abody.get("content", []) if isinstance(b, dict))
    ck.check(f"{label}: Anthropic /v1/messages nonstream",
             status == 200 and isinstance(abody, dict) and abody.get("type") == "message" and bool(atext.strip()),
             f"HTTP {status} text={atext!r}")
    out[label + "_anthropic"] = {"text": atext}
    return {"text": atext}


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


def _prefix_cache_checks(port: int, ck: Checker, label: str, health: dict, chat_obj: dict,
                         first_content: str, timeout: float = 300.0) -> dict:
    hits_before = int(health.get("prefix_cache_hits") or 0)
    toks_before = int(health.get("prefix_cache_tokens") or 0)
    status2, _, body2, _ = request(port, "POST", "/v1/chat/completions", chat_obj, timeout=timeout)
    content2 = ""
    if status2 == 200 and isinstance(body2, dict):
        content2 = ((body2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    status_h, _, health2, _ = request(port, "GET", "/health", timeout=30)
    health2 = health2 if isinstance(health2, dict) else {}
    hits_after = int(health2.get("prefix_cache_hits") or 0)
    toks_after = int(health2.get("prefix_cache_tokens") or 0)
    ck.check(f"{label}: prefix cache hit increments",
             hits_after > hits_before or toks_after > toks_before,
             f"hits {hits_before}->{hits_after} tokens {toks_before}->{toks_after}")
    ck.check(f"{label}: repeated answer unchanged", content2.strip() == first_content.strip(),
             f"{content2!r} vs {first_content!r}")
    return {"repeat_content": content2, "prefix_cache_hits": hits_after,
            "prefix_cache_tokens": toks_after}


def run_a(args, ck: Checker, out: dict) -> None:
    prompt = CHAT_PROMPT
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
            check_health_alias(args.port, ck, health, f"a/{label}")
            status, _, models, _ = request(args.port, "GET", "/v1/models")
            ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
            ck.check(f"a/{label}: /v1/models", status == 200 and bool(ids), f"ids={ids}")
            model_id = ids[0] if ids else "any"
            extra = {"chat_template_kwargs": {"enable_thinking": False}}
            surface = check_openai_surface(args.port, ck, out, f"a/{label}", model_id,
                                           chat_extra=extra, responses_extra=extra)
            check_anthropic_nonstream(args.port, ck, out, f"a/{label}", model_id)
            chat_obj = {"model": model_id, "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 8, "temperature": 0, **extra}
            _prefix_cache_checks(args.port, ck, f"a/{label}", health, chat_obj, surface.get("chat_content", ""))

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
                        (cli_json.get("content") or "").strip() == surface.get("chat_content", "").strip()
                        if isinstance(cli_json, dict) and "content" in cli_json else None
                    ),
                }
            except Exception as exc:  # noqa: BLE001
                out.setdefault("cli", {})[label] = {"error": str(exc)}


def run_b(args, ck: Checker, out: dict) -> None:
    model = args.model
    if not model or not Path(model).is_file():
        ck.check("b: model exists", False, "model not provided or missing")
        return
    log = Path(args.log_dir) / "server_b.log"
    argv = [args.server, model, "--port", str(args.port), "--ctx", str(args.ctx)]
    for extra in args.server_arg or []:
        argv.extend(extra.split())
    with ServerProcess(argv, args.cwd, log) as srv:
        try:
            health = wait_health(args.port, srv.proc, timeout=240)
        except Exception as exc:  # noqa: BLE001
            ck.check("b: server healthy", False, str(exc))
            return
        ck.check("b: /health status ok", health.get("status") == "ok", repr(health.get("status")))
        ck.check("b: /health architecture dory2", health.get("architecture") == "dory2",
                 repr(health.get("architecture")))
        ck.check("b: /health fields",
                 bool(health.get("model")) and health.get("ctx") == args.ctx
                 and isinstance(health.get("kv_bytes"), int) and health["kv_bytes"] >= 0
                 and "prefix_cache_hits" in health and "prefix_cache_tokens" in health,
                 f"ctx={health.get('ctx')} kv_bytes={health.get('kv_bytes')}")
        check_health_alias(args.port, ck, health, "b")
        status, _, models, _ = request(args.port, "GET", "/v1/models")
        ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
        ck.check("b: /v1/models", status == 200 and bool(ids), f"ids={ids}")
        model_id = ids[0] if ids else "any"
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        surface = check_openai_surface(args.port, ck, out, "b", model_id,
                                       chat_extra=extra, responses_extra=extra)
        check_anthropic_nonstream(args.port, ck, out, "b", model_id)
        chat_obj = {"model": model_id, "messages": [{"role": "user", "content": CHAT_PROMPT}],
                    "max_tokens": 8, "temperature": 0, **extra}
        _prefix_cache_checks(args.port, ck, "b", health, chat_obj, surface.get("chat_content", ""))


def run_c(args, ck: Checker, out: dict) -> None:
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
        check_health_alias(args.port, ck, health, "c")
        status, _, models, _ = request(args.port, "GET", "/v1/models")
        ids = [m.get("id") for m in (models or {}).get("data", [])] if isinstance(models, dict) else []
        ck.check("c: /v1/models", status == 200 and model_id in ids, f"ids={ids}")
        model_id = ids[0] if ids else model_id

        chat_extra = {"reasoning_effort": "none"}
        responses_extra = {"enable_thinking": False}
        surface = check_openai_surface(args.port, ck, out, "c", model_id,
                                       chat_extra=chat_extra, responses_extra=responses_extra,
                                       chat_expect="4")
        first = {
            "content": surface.get("chat_content", ""),
            "usage": None,
        }
        # Re-request once to record usage details for the cache check.
        chat_obj = {"model": model_id, "messages": [{"role": "user", "content": CHAT_PROMPT}],
                    "max_tokens": 8, "temperature": 0, **chat_extra}
        status1, _, body1, _ = request(args.port, "POST", "/v1/chat/completions", chat_obj, timeout=600)
        if status1 == 200 and isinstance(body1, dict):
            first["usage"] = body1.get("usage")
            first["fermion_stats"] = body1.get("fermion_stats")
        out["first"] = first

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
            content2 = ((body2.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = body2.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            stats = body2.get("fermion_stats") or {}
            cache_source = stats.get("cache_source")
            prefill_new = stats.get("prefill_new_tokens")
        out["repeat"] = {
            "content": content2, "cached_tokens": cached,
            "cache_source": cache_source, "prefill_new_tokens": prefill_new,
        }
        ck.check("c: repeated answer unchanged", content2.strip() == first["content"].strip(),
                 f"{content2!r} vs {first['content']!r}")
        prompt_tokens = 0
        if isinstance(first.get("usage"), dict):
            prompt_tokens = int(first["usage"].get("prompt_tokens") or 0)
        ck.check("c: repeated prompt cache hit",
                 bool(cached) or (cache_source in ("prompt_state", "previous_turn"))
                 or (isinstance(prefill_new, int) and prompt_tokens and prefill_new < prompt_tokens),
                 f"cached_tokens={cached} cache_source={cache_source} prefill_new={prefill_new}")


def _add_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=["a", "b", "c"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--server")
    ap.add_argument("--server-arg", action="append", default=[],
                    help="extra server argument string (repeatable; b only)")
    ap.add_argument("--bcpp")
    ap.add_argument("--cwd")
    ap.add_argument("--official-model")
    ap.add_argument("--cyber-model")
    ap.add_argument("--model")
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
    required = {
        "a": ("server", "bcpp", "cwd", "official_model", "cyber_model"),
        "b": ("server", "cwd", "model"),
        "c": ("python", "clone", "weights", "lib"),
    }[args.backend]
    missing = [name for name in required if not getattr(args, name)]
    if missing:
        print(f"missing required arguments for backend {args.backend}: {missing}", file=sys.stderr)
        return 2
    if args.backend == "a":
        run_a(args, ck, out)
        tag = "SERVER_E2E_A"
    elif args.backend == "b":
        run_b(args, ck, out)
        tag = "SERVER_E2E_B"
    else:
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
