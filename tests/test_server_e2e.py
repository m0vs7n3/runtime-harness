#!/usr/bin/env python3
"""Offline unit tests for scripts/server_e2e.py (stdlib fake HTTP server; no GPU/weights)."""
from __future__ import annotations

import importlib.util
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("server_e2e", ROOT_DIR / "scripts" / "server_e2e.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


SE = _load()


def start_fake(state: dict):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test output quiet
            pass

        def _send(self, status: int, body, ctype: str = "application/json"):
            if isinstance(body, (dict, list)):
                data = json.dumps(body).encode("utf-8")
            elif isinstance(body, str):
                data = body.encode("utf-8")
            else:
                data = body
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except ValueError:
                return {}

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            model_id = state["model_id"]
            health = dict(state["health"])
            if path in ("/health", "/v1/health"):
                self._send(200, health)
            elif path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": model_id, "object": "model"}]})
            elif path.startswith("/v1/models/"):
                mid = path.rsplit("/", 1)[-1]
                if mid == model_id:
                    self._send(200, {"id": model_id, "object": "model"})
                else:
                    self._send(404, {"error": {"message": "model not found", "type": "invalid_request_error",
                                               "param": None, "code": state.get("unknown_code", "model_not_found")}})
            elif path == "/metrics":
                self._send(200, "# TYPE neutrino_requests_total counter\nneutrino_requests_total 1\n",
                           "text/plain; version=0.0.4; charset=utf-8")
            else:
                self._send(404, {"error": {"message": "not found", "code": "not_found"}})

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            obj = self._read_json()
            stream = bool(obj.get("stream"))
            mismatch = bool(state.get("stream_mismatch"))
            if path == "/v1/chat/completions":
                text = state.get("chat_text", "4")
                if not stream:
                    self._send(200, {
                        "id": "chatcmpl-test", "object": "chat.completion",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": text,
                                                 "reasoning_content": "thinking"}}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                    })
                else:
                    stext = text + "-stream" if mismatch else text
                    frames = [
                        {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
                        {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {"content": stext}, "finish_reason": None}]},
                        {"id": "chatcmpl-test", "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                    ]
                    raw = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
                    self._send(200, raw, "text/event-stream")
            elif path == "/v1/completions":
                text = state.get("completion_text", "Paris")
                if not stream:
                    self._send(200, {
                        "id": "cmpl-test", "object": "text_completion",
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                    })
                else:
                    stext = text + "-stream" if mismatch else text
                    frames = [
                        {"id": "cmpl-test", "object": "text_completion",
                         "choices": [{"index": 0, "text": stext, "finish_reason": None}]},
                        {"id": "cmpl-test", "object": "text_completion",
                         "choices": [{"index": 0, "text": "", "finish_reason": "stop"}]},
                    ]
                    raw = "".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n"
                    self._send(200, raw, "text/event-stream")
            elif path == "/v1/responses":
                text = state.get("responses_text", "4")
                response_obj = {
                    "id": "resp_test", "object": "response", "status": "completed", "error": None,
                    "output": [{"type": "message", "id": "msg_1",
                                "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                    "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
                }
                if "output_text" in state.get("responses_shape", "output"):
                    response_obj["output_text"] = text
                if not stream:
                    self._send(200, response_obj)
                else:
                    stext = text + "-stream" if mismatch else text
                    seq = 0
                    events = []

                    def ev(name, payload):
                        nonlocal seq
                        payload = dict(payload, type=name, sequence_number=seq)
                        seq += 1 if not state.get("duplicate_seq") else 0
                        events.append(f"event: {name}\ndata: {json.dumps(payload)}\n\n")

                    ev("response.created", {"response": {"id": "resp_test", "object": "response",
                                                         "status": "in_progress", "output": []}})
                    ev("response.output_text.delta", {"item_id": "msg_1", "output_index": 0,
                                                      "content_index": 0, "delta": stext})
                    if not state.get("omit_terminal"):
                        ev("response.completed", {"response": dict(response_obj, output=[{
                            "type": "message", "content": [{"type": "output_text", "text": text}]}])})
                    raw = "".join(events)
                    if state.get("responses_use_done"):
                        raw += "data: [DONE]\n\n"
                    self._send(200, raw, "text/event-stream")
            elif path == "/v1/messages":
                text = state.get("anthropic_text", "4")
                self._send(200, {"id": "msg_test", "type": "message", "role": "assistant",
                                 "content": [{"type": "text", "text": text}],
                                 "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 1}})
            else:
                self._send(404, {"error": {"message": "not found", "code": "not_found"}})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def health_state(**overrides) -> dict:
    health = {"status": "ok", "architecture": "lfm3", "model": "fake-model",
              "ctx": 4096, "kv_bytes": 1024, "prefix_cache_hits": 0, "prefix_cache_tokens": 0}
    health.update(overrides)
    return {"model_id": "fake-model", "health": health}


class ServerE2EUnitTests(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for server, thread in self.servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def fake(self, state: dict) -> int:
        server, thread = start_fake(state)
        self.servers.append((server, thread))
        return server.server_address[1]

    def test_sse_parsers_cover_chat_completions_and_responses(self):
        chat_raw = (
            ": keep-alive\n\n"
            'data: {"choices":[{"delta":{"reasoning_content":"think "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"4"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )
        chat = SE.summarize_chat_stream(SE.parse_sse(chat_raw))
        self.assertEqual(chat["text"], "4")
        self.assertEqual(chat["reasoning"], "think ")
        self.assertEqual(chat["finish_reason"], "stop")
        self.assertTrue(chat["done"])

        comp_raw = ('data: {"object":"text_completion","choices":[{"text":"Par","finish_reason":null}]}\n\n'
                    'data: {"object":"text_completion","choices":[{"text":"is","finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n")
        comp = SE.summarize_completions_stream(SE.parse_sse(comp_raw))
        self.assertEqual(comp["text"], "Paris")
        self.assertEqual(comp["objects"], ["text_completion"])
        self.assertEqual(comp["finish_reason"], "stop")
        self.assertTrue(comp["done"])

        resp_raw = (
            "event: response.created\n"
            'data: {"type":"response.created","sequence_number":0,"response":{"status":"in_progress"}}\n\n'
            "event: response.output_text.delta\n"
            'data: {"type":"response.output_text.delta","sequence_number":1,"delta":"4"}\n\n'
            "event: response.completed\n"
            'data: {"type":"response.completed","sequence_number":2,'
            '"response":{"status":"completed","output":[{"type":"message","content":[{"type":"output_text","text":"4"}]}]}}\n\n'
        )
        events = SE.parse_sse(resp_raw)
        resp = SE.summarize_responses_stream(events)
        self.assertEqual(resp["text"], "4")
        self.assertEqual(resp["terminal"], "response.completed")
        self.assertFalse(resp["done"])
        self.assertTrue(resp["sequence_ok"])
        self.assertIn("response.output_text.delta", resp["types"])

    def test_responses_parser_flags_done_and_non_monotonic_sequences(self):
        raw = ('data: {"type":"response.output_text.delta","sequence_number":2,"delta":"x"}\n\n'
               'data: {"type":"response.output_text.delta","sequence_number":2,"delta":"y"}\n\n'
               "data: [DONE]\n\n")
        resp = SE.summarize_responses_stream(SE.parse_sse(raw))
        self.assertTrue(resp["done"])
        self.assertFalse(resp["sequence_ok"])
        self.assertEqual(resp["text"], "xy")

    def test_responses_text_extraction(self):
        self.assertEqual(SE.responses_text({"output_text": "hi"}), "hi")
        body = {"output": [{"type": "reasoning", "content": []},
                           {"type": "message", "content": [{"type": "output_text", "text": "Hello "},
                                                           {"type": "output_text", "text": "world"}]}]}
        self.assertEqual(SE.responses_text(body), "Hello world")
        self.assertEqual(SE.responses_text({}), "")

    def test_openai_surface_passes_against_fake_server(self):
        port = self.fake(health_state())
        ck = SE.Checker()
        out: dict = {}
        surface = SE.check_openai_surface(port, ck, out, "fake", "fake-model", chat_expect="4")
        self.assertTrue(ck.passed, [c for c in ck.checks if not c["ok"]])
        self.assertEqual(surface["chat_content"], "4")
        self.assertEqual(surface["chat_stream_content"], "4")
        self.assertEqual(surface["completions_text"], "Paris")
        self.assertEqual(surface["completions_stream_text"], "Paris")
        self.assertEqual(surface["responses_text"], "4")
        self.assertEqual(surface["responses_stream_terminal"], "response.completed")
        self.assertIn("response.output_text.delta", surface["responses_stream_types"])
        names = [c["name"] for c in ck.checks]
        for wanted in ("GET /v1/models/{id}", "OpenAI completions nonstream", "completions stream [DONE]",
                       "Responses nonstream", "Responses SSE terminal event", "Responses SSE has no [DONE] terminator",
                       "Responses stream == nonstream", "completions stream == nonstream"):
            self.assertTrue(any(wanted in n for n in names), wanted)

    def test_openai_surface_detects_mismatches(self):
        state = health_state()
        state.update({
            "stream_mismatch": True,
            "unknown_code": "wrong_code",
            "responses_use_done": True,
        })
        port = self.fake(state)
        ck = SE.Checker()
        SE.check_openai_surface(port, ck, {}, "fake", "fake-model", chat_expect="4")
        self.assertFalse(ck.passed)
        failed = [c["name"] for c in ck.checks if not c["ok"]]
        self.assertTrue(any("unknown model" in n for n in failed), failed)
        self.assertTrue(any("chat stream == nonstream" in n for n in failed), failed)
        self.assertTrue(any("completions stream == nonstream" in n for n in failed), failed)
        self.assertTrue(any("Responses stream == nonstream" in n for n in failed), failed)
        self.assertTrue(any("Responses SSE has no [DONE]" in n for n in failed), failed)

    def test_openai_surface_detects_missing_terminal_event(self):
        state = health_state()
        state["omit_terminal"] = True
        port = self.fake(state)
        ck = SE.Checker()
        SE.check_openai_surface(port, ck, {}, "fake", "fake-model")
        self.assertFalse(ck.passed)
        self.assertTrue(any("Responses SSE terminal event" in c["name"] and not c["ok"] for c in ck.checks))

    def test_health_alias_and_anthropic_checks(self):
        state = health_state()
        state["health"]["backend"] = "vulkan"
        port = self.fake(state)
        ck = SE.Checker()
        out: dict = {}
        status, _, health, _ = SE.request(port, "GET", "/health")
        self.assertEqual(status, 200)
        alias = SE.check_health_alias(port, ck, health, "fake")
        self.assertEqual(alias.get("status"), "ok")
        anth = SE.check_anthropic_nonstream(port, ck, out, "fake", "fake-model")
        self.assertEqual(anth["text"], "4")
        self.assertTrue(ck.passed, [c for c in ck.checks if not c["ok"]])

    def test_health_alias_detects_field_mismatch(self):
        class MismatchHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                body = ({"status": "ok", "architecture": "lfm3", "ctx": 4096} if self.path == "/health"
                        else {"status": "ok", "architecture": "dory2", "ctx": 4096})
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MismatchHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append((server, thread))
        port = server.server_address[1]
        ck = SE.Checker()
        health = {"status": "ok", "architecture": "lfm3", "ctx": 4096}
        SE.check_health_alias(port, ck, health, "fake")
        self.assertFalse(ck.passed)
        self.assertTrue(any("/v1/health matches /health" in c["name"] and not c["ok"] for c in ck.checks))

    def test_port_validation(self):
        for bad in (8080, 8090, 8000, 18100, 0):
            with self.assertRaises(SystemExit):
                SE.validate_port(bad)
        for good in (18091, 18093, 18099):
            SE.validate_port(good)


if __name__ == "__main__":
    unittest.main(verbosity=2)
