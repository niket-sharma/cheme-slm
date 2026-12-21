"""Local HTTP API (F6-02): ``GET /health``, ``GET /model-info``, ``POST /v1/answer``.

``GET /`` serves the demo page (``static/index.html``: one file, no external resources) and
``GET /examples`` its example questions (``ui_examples`` in the config).

Standard library only (`http.server`), bound to a loopback address (the config loader refuses
anything else). One model worker thread runs every answer, so generation never runs
concurrently; at most ``max_pending`` requests wait behind it and further ones get 503. A request
that waits longer than ``timeout_s`` gets 504 (the worker finishes the in-flight generation,
which `max_new_tokens` bounds, and its result is discarded). Bodies over ``max_body_bytes`` are
refused unread (413).

``POST /v1/answer`` takes ``{"mode", "question"?, "request"?}``. A body the server cannot read
(bad JSON, wrong shape, unknown keys) gets 400 with ``{"error": {"code", "message"}}``. Anything
the application service answers, including its own structured rejections (``invalid_request``,
``infeasible``, ...), is 200 with the full `AnswerResponse` as JSON.

Every request is appended to a JSONL log: mode, statuses, failure class, token counts and
latency. Question and answer text are written only when ``log_prompts`` is true.

    uv run python -m cheme_slm.api.main --config configs/api.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import queue
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from cheme_slm.application import prompts as P
from cheme_slm.application.service import AnswerRequest, AnswerResponse, ApplicationService
from cheme_slm.config import ApiConfig, load_api_config, load_application_config

BODY_KEYS = {"mode", "question", "request"}
OK_STATUSES = {"ok", "unchecked"}
UI_PAGE = Path(__file__).parent / "static" / "index.html"
# The page is one inline file that talks only to this server; model and passage text can never
# load anything else, and no other site can frame it.
UI_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'",
    "Cache-Control": "no-cache",
}


class Overloaded(RuntimeError):
    pass


class Worker:
    """One thread that runs jobs in order from a bounded queue."""

    def __init__(self, max_pending: int):
        self._q: queue.Queue[tuple[Callable[[], Any], Future] | None] = queue.Queue(max_pending)
        self._t = threading.Thread(target=self._run, name="model-worker", daemon=True)
        self._t.start()

    def submit(self, fn: Callable[[], Any]) -> Future:
        fut: Future = Future()
        try:
            self._q.put_nowait((fn, fut))
        except queue.Full:
            raise Overloaded("too many pending requests") from None
        return fut

    def _run(self) -> None:
        while True:
            job = self._q.get()
            if job is None:
                return
            fn, fut = job
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn())
            except BaseException as e:  # reported to the waiting request as internal_error
                fut.set_exception(e)

    def close(self) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass


def to_json(resp: AnswerResponse) -> dict[str, Any]:
    return dataclasses.asdict(resp)


def failure_class(resp: AnswerResponse) -> str:
    if resp.fallback:
        return "fallback"
    if resp.validation_status in OK_STATUSES and resp.error_code is None:
        return "none"
    return resp.error_code or resp.validation_status


class ApiApp:
    """Transport-independent request handling; `make_server` wraps it in HTTP."""

    def __init__(self, service: ApplicationService, cfg: ApiConfig, info: Mapping[str, Any]):
        self.service = service
        self.cfg = cfg
        self.info = dict(info)
        self.worker = Worker(cfg.max_pending)
        self._log_lock = threading.Lock()
        self.ui_page = UI_PAGE.read_bytes()
        self.ui_examples: list[dict] = []
        if cfg.ui_examples is not None:
            self.ui_examples = json.loads(Path(cfg.ui_examples).read_text("utf-8"))["examples"]
        Path(cfg.log_path).parent.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self.worker.close()

    # -- endpoints --

    def health(self) -> tuple[int, dict]:
        return 200, {"status": "ok"}

    def examples(self) -> tuple[int, dict]:
        return 200, {"examples": self.ui_examples}

    def model_info(self) -> tuple[int, dict]:
        b, r = self.service.backend, self.service.retriever
        retrieval = None
        if r is not None:
            m = r.index.manifest
            retrieval = {
                "chunks": m.get("chunks"),
                "chunks_sha256": m.get("chunks_sha256"),
                "sources": m.get("sources"),
            }
        return 200, {
            **self.info,
            "model_version": b.model_version,
            "backend_id": b.backend_id,
            "modes": list(P.MODES),
            "max_seq_len": b.max_seq_len,
            "retrieval": retrieval,
            "limits": {
                "max_body_bytes": self.cfg.max_body_bytes,
                "max_question_chars": self.service.max_question_chars,
                "max_new_tokens": self.service.max_new_tokens,
                "timeout_s": self.cfg.timeout_s,
                "max_pending": self.cfg.max_pending,
            },
        }

    def answer(self, raw: bytes) -> tuple[int, dict]:
        t0 = time.monotonic()
        rec: dict[str, Any] = {"endpoint": "/v1/answer", "mode": None}
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            return self._fail(rec, t0, 400, "invalid_json", "body is not valid JSON")
        problem = _body_problem(body)
        if problem:
            return self._fail(rec, t0, 400, "invalid_request", problem)
        rec["mode"] = body["mode"]
        if self.cfg.log_prompts:
            rec["question"] = body.get("question", "")
            rec["request"] = body.get("request")
        req = AnswerRequest(
            mode=body["mode"], question=body.get("question", ""), request=body.get("request")
        )
        try:
            fut = self.worker.submit(lambda: self.service.answer(req))
        except Overloaded:
            return self._fail(rec, t0, 503, "overloaded", "the model worker is busy; retry")
        try:
            resp: AnswerResponse = fut.result(timeout=self.cfg.timeout_s)
        except FutureTimeout:
            fut.cancel()
            return self._fail(rec, t0, 504, "timeout", f"no answer within {self.cfg.timeout_s} s")
        except Exception:
            return self._fail(rec, t0, 500, "internal_error", "the request failed")
        u = resp.usage
        rec.update(
            request_id=resp.request_id,
            http_status=200,
            validation_status=resp.validation_status,
            error_code=resp.error_code,
            failure_class=failure_class(resp),
            fallback=resp.fallback,
            prompt_tokens=u.get("prompt_tokens", 0),
            completion_tokens=u.get("completion_tokens", 0),
            generations=u.get("generations", 0),
            model_version=resp.model_version,
        )
        if self.cfg.log_prompts:
            rec["answer"] = resp.answer
        self._log(rec, t0)
        return 200, to_json(resp)

    # -- helpers --

    def _fail(self, rec: dict, t0: float, status: int, code: str, msg: str) -> tuple[int, dict]:
        rec.update(
            request_id=None,
            http_status=status,
            validation_status=None,
            error_code=code,
            failure_class=code,
            fallback=False,
            prompt_tokens=0,
            completion_tokens=0,
            generations=0,
        )
        self._log(rec, t0)
        return status, {"error": {"code": code, "message": msg}}

    def _log(self, rec: dict, t0: float) -> None:
        rec["latency_ms"] = round((time.monotonic() - t0) * 1000, 1)
        rec["ts"] = datetime.now(UTC).isoformat(timespec="milliseconds")
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True)
        with self._log_lock, open(self.cfg.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def oversized(self) -> tuple[int, dict]:
        return self._fail(
            {"endpoint": "/v1/answer", "mode": None},
            time.monotonic(),
            413,
            "input_too_large",
            f"body exceeds {self.cfg.max_body_bytes} bytes",
        )


def _body_problem(body: Any) -> str | None:
    if not isinstance(body, dict):
        return "body must be a JSON object"
    extra = set(body) - BODY_KEYS
    if extra:
        return f"unknown keys {sorted(extra)}; allowed {sorted(BODY_KEYS)}"
    if "mode" not in body:
        return "mode is required"
    if "question" in body and not isinstance(body["question"], str):
        return "question must be a string"
    if body.get("request") is not None and not isinstance(body["request"], dict):
        return "request must be an object"
    return None


def make_server(app: ApiApp) -> ThreadingHTTPServer:
    routes_get = {
        "/health": app.health,
        "/model-info": app.model_info,
        "/examples": app.examples,
    }

    class Handler(BaseHTTPRequestHandler):
        server_version = "cheme-slm"
        sys_version = ""

        def log_message(self, *args: Any) -> None:  # the JSONL log replaces stderr access logs
            pass

        def _send(self, status: int, body: Mapping[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self._send_bytes(status, data, "application/json", {})

        def _send_bytes(
            self, status: int, data: bytes, ctype: str, headers: Mapping[str, str]
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send_bytes(200, app.ui_page, "text/html; charset=utf-8", UI_HEADERS)
            elif self.path in routes_get:
                self._send(*routes_get[self.path]())
            elif self.path == "/v1/answer":
                self._send(405, {"error": {"code": "method_not_allowed", "message": "use POST"}})
            else:
                self._send(404, {"error": {"code": "not_found", "message": self.path}})

        def do_POST(self) -> None:
            if self.path == "/" or self.path in routes_get:
                self._send(405, {"error": {"code": "method_not_allowed", "message": "use GET"}})
                return
            if self.path != "/v1/answer":
                self._send(404, {"error": {"code": "not_found", "message": self.path}})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n < 0 or n > app.cfg.max_body_bytes:
                self.close_connection = True
                self._send(*app.oversized())
                return
            self._send(*app.answer(self.rfile.read(n)))

    srv = ThreadingHTTPServer((app.cfg.host, app.cfg.port), Handler)
    srv.daemon_threads = True
    return srv


def build_app(cfg: ApiConfig, device: str) -> ApiApp:
    app_cfg = load_application_config(cfg.application)
    service = ApplicationService.from_config(app_cfg, device=device)
    bundle = getattr(service.backend, "bundle", None)
    info: dict[str, Any] = {"bundle": app_cfg.bundle}
    if bundle is not None:
        info["name"] = bundle.config.get("name")
        info["param_count"] = bundle.config.get("param_count")
        info["generation"] = dict(service.backend.generation)
        info["license_note"] = "see the bundle README.md and provenance.json"
    return ApiApp(service, cfg, info)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/api.yaml")
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto")
    ap.add_argument("--port", type=int, default=None, help="override the config port")
    args = ap.parse_args(argv)
    cfg = load_api_config(args.config)
    if args.port is not None:
        cfg = dataclasses.replace(cfg, port=args.port)
        cfg.validate()
    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    app = build_app(cfg, device)
    srv = make_server(app)
    host, port = srv.server_address[:2]
    print(f"cheme-slm demo and API on http://{host}:{port} ({device}); log {cfg.log_path}")
    print("open that address in a browser; Ctrl+C stops the server", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
