"""F6-02: the local API (health, model info, answers, limits, timeout, one worker, log) and CLI."""

import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from cheme_slm.api.main import ApiApp, make_server
from cheme_slm.application import cli
from cheme_slm.application.service import ApplicationService, Generation
from cheme_slm.config import ApiConfig, ConfigError, load_api_config
from cheme_slm.inference.bundle import chat_template
from cheme_slm.posttrain.formatting import IM_END
from cheme_slm.tokenization.adapter import ChemeTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOK = ChemeTokenizer.load(ROOT / "artifacts" / "tokenizer")
EXAMPLES = json.loads((ROOT / "examples" / "streams.json").read_text())
MIXER = EXAMPLES["demos"]["mixer"]
SECRET = "my private question about plant 7"


class Fake:
    """Replies with a fixed sentence; optionally slow; tracks concurrent generate calls."""

    backend_id = "fake"
    model_version = "fake@test"
    max_seq_len = 2048

    def __init__(self, reply="Outlet total is 150 kg/h.\nFINAL: 150 kg/h", delay=0.0):
        self.tokenizer = TOK
        self.chat_template = chat_template()
        self.reply, self.delay = reply, delay
        self.active = self.peak = self.calls = 0
        self.lock = threading.Lock()

    def generate(self, ids, max_new_tokens):
        with self.lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        try:
            time.sleep(self.delay)
            text = self.reply + IM_END
            return Generation(text, len(ids), len(TOK.encode(self.reply)) + 1, "stop")
        finally:
            with self.lock:
                self.active -= 1


def make_service(backend):
    return ApplicationService(
        backend,
        None,
        max_new_tokens=64,
        max_question_chars=500,
        passage_max_words=80,
        max_source_tokens=600,
        min_support=0.7,
        number_rtol=1e-6,
    )


def api_cfg(tmp_path, **over):
    kw = dict(
        application="configs/application.yaml",
        host="127.0.0.1",
        port=0,
        max_body_bytes=8192,
        timeout_s=10.0,
        max_pending=4,
        log_path=str(tmp_path / "log" / "requests.jsonl"),
        log_prompts=False,
    )
    kw.update(over)
    return ApiConfig(**kw)


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(backend=None, **over):
        backend = backend or Fake()
        cfg = api_cfg(tmp_path, **over)
        app = ApiApp(make_service(backend), cfg, info={"bundle": "test"})
        srv = make_server(app)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append((srv, app))
        return f"http://127.0.0.1:{srv.server_address[1]}", app, backend, cfg

    yield start
    for srv, app in servers:
        srv.shutdown()
        srv.server_close()
        app.close()


def call(url, path, body=None, method=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(url + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def log_lines(cfg):
    p = Path(cfg.log_path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


# --- endpoints -----------------------------------------------------------------------------------


def test_health_and_model_info(serve):
    url, *_ = serve()
    assert call(url, "/health") == (200, {"status": "ok"})
    code, info = call(url, "/model-info")
    assert code == 200
    assert info["model_version"] == "fake@test" and info["backend_id"] == "fake"
    assert info["modes"] == ["direct", "grounded", "calculate"]
    assert info["limits"]["max_body_bytes"] == 8192 and info["limits"]["max_question_chars"] == 500
    assert info["retrieval"] is None and info["bundle"] == "test"


def test_answer_typed_mixer(serve):
    url, *_ = serve()
    code, r = call(url, "/v1/answer", {"mode": "calculate", "request": MIXER["request"]})
    assert code == 200
    assert r["validation_status"] == "ok" and r["error_code"] is None
    tr = r["tool_results"][0]
    assert tr["status"] == "ok" and tr["value"]["outlet"]["total"] == 150.0
    assert tr["value"]["max_relative_residual"] <= 1e-9
    assert r["usage"]["completion_tokens"] > 0 and r["request_id"]


def test_invalid_request_is_a_structured_error(serve):
    url, *_ = serve()
    bad = EXAMPLES["demos"]["invalid"]["request"]
    code, r = call(url, "/v1/answer", {"mode": "calculate", "request": bad})
    assert code == 200 and r["error_code"] == "infeasible"
    assert r["validation_status"] == "tool_error"
    code, r = call(url, "/v1/answer", {"mode": "oracle", "question": "hi"})
    assert code == 200 and r["error_code"] == "invalid_request"


@pytest.mark.parametrize(
    ("raw", "code", "err"),
    [
        (b"{not json", 400, "invalid_json"),
        (b"[1, 2]", 400, "invalid_request"),
        (json.dumps({"mode": "direct", "question": "q", "extra": 1}).encode(), 400,
         "invalid_request"),
        (json.dumps({"question": "q"}).encode(), 400, "invalid_request"),
    ],
)  # fmt: skip
def test_malformed_bodies(serve, raw, code, err):
    url, *_ = serve()
    status, body = call(url, "/v1/answer", raw=raw, method="POST")
    assert status == code and body["error"]["code"] == err


def test_body_size_limit(serve):
    url, _, backend, cfg = serve(max_body_bytes=200)
    status, body = call(url, "/v1/answer", {"mode": "direct", "question": "x" * 400})
    assert status == 413 and body["error"]["code"] == "input_too_large"
    assert backend.calls == 0
    assert log_lines(cfg)[-1]["failure_class"] == "input_too_large"


def test_question_length_limit_from_application(serve):
    url, _, backend, _ = serve()
    status, r = call(url, "/v1/answer", {"mode": "direct", "question": "x" * 501})
    assert status == 200 and r["error_code"] == "input_too_large" and backend.calls == 0


def test_unknown_path_and_method(serve):
    url, *_ = serve()
    assert call(url, "/nope")[0] == 404
    assert call(url, "/v1/answer")[0] == 405  # GET
    assert call(url, "/health", body={}, method="POST")[0] == 405


# --- timeout, one worker, back-pressure ----------------------------------------------------------


def test_timeout(serve):
    url, _, _, cfg = serve(Fake(delay=1.0), timeout_s=0.2)
    status, body = call(url, "/v1/answer", {"mode": "direct", "question": "hello"})
    assert status == 504 and body["error"]["code"] == "timeout"
    rec = log_lines(cfg)[-1]
    assert rec["failure_class"] == "timeout" and rec["mode"] == "direct"


def test_one_model_worker(serve):
    url, _, backend, _ = serve(Fake(delay=0.15))
    out = []
    ts = [
        threading.Thread(
            target=lambda: out.append(call(url, "/v1/answer", {"mode": "direct", "question": "q"}))
        )
        for _ in range(4)
    ]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert [c for c, _ in out] == [200] * 4
    assert backend.calls == 4 and backend.peak == 1


def test_overload_returns_503(serve):
    url, _, _, cfg = serve(Fake(delay=0.5), max_pending=1)
    out = []
    ts = [
        threading.Thread(
            target=lambda: out.append(call(url, "/v1/answer", {"mode": "direct", "question": "q"}))
        )
        for _ in range(4)
    ]
    for t in ts:
        t.start()
        time.sleep(0.02)
    for t in ts:
        t.join()
    codes = sorted(c for c, _ in out)
    assert 503 in codes and 200 in codes
    assert any(r["failure_class"] == "overloaded" for r in log_lines(cfg))


def test_internal_error_is_not_leaked(serve):
    class Broken(Fake):
        def generate(self, ids, max_new_tokens):
            raise RuntimeError("secret stack detail")

    url, _, _, cfg = serve(Broken())
    status, body = call(url, "/v1/answer", {"mode": "direct", "question": "q"})
    assert status == 500 and body["error"]["code"] == "internal_error"
    assert "secret" not in json.dumps(body)
    assert log_lines(cfg)[-1]["failure_class"] == "internal_error"


# --- request log ---------------------------------------------------------------------------------


def test_log_has_no_prompt_text_by_default(serve):
    url, _, _, cfg = serve()
    call(url, "/v1/answer", {"mode": "direct", "question": SECRET})
    call(url, "/v1/answer", {"mode": "calculate", "request": MIXER["request"]})
    recs = log_lines(cfg)
    assert len(recs) == 2
    for r in recs:
        assert {"ts", "request_id", "mode", "http_status", "validation_status", "failure_class",
                "prompt_tokens", "completion_tokens", "latency_ms"} <= set(r)  # fmt: skip
        assert "question" not in r and "answer" not in r
    assert recs[0]["mode"] == "direct" and recs[0]["failure_class"] == "none"
    assert recs[1]["completion_tokens"] > 0 and recs[1]["latency_ms"] >= 0
    assert SECRET not in Path(cfg.log_path).read_text()


def test_log_prompts_when_enabled(serve):
    url, _, _, cfg = serve(log_prompts=True)
    call(url, "/v1/answer", {"mode": "direct", "question": SECRET})
    rec = log_lines(cfg)[-1]
    assert rec["question"] == SECRET and rec["answer"]


def test_fallback_is_a_failure_class(serve):
    url, _, _, cfg = serve(Fake(reply="The outlet is 999 kg/h.\nFINAL: 999 kg/h"))
    code, r = call(url, "/v1/answer", {"mode": "calculate", "request": MIXER["request"]})
    assert code == 200 and r["fallback"] is True
    assert log_lines(cfg)[-1]["failure_class"] == "fallback"


# --- config --------------------------------------------------------------------------------------


def test_config_loopback_only(tmp_path):
    cfg = load_api_config(ROOT / "configs" / "api.yaml")
    assert cfg.host == "127.0.0.1" and cfg.log_prompts is False
    with pytest.raises(ConfigError):
        api_cfg(tmp_path, host="0.0.0.0").validate()
    with pytest.raises(ConfigError):
        api_cfg(tmp_path, max_pending=0).validate()


# --- CLI -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mixer", "splitter", "reactor", "invalid"])
def test_cli_demo_checks(name, capsys):
    svc = make_service(Fake(reply="Done.\nFINAL: see tool result"))
    assert cli.run_demo(svc, name, EXAMPLES) == 0
    out = capsys.readouterr().out
    assert "expectation: PASS" in out


def test_cli_demo_detects_wrong_expectation(capsys):
    ex = json.loads(json.dumps(EXAMPLES))
    ex["demos"]["mixer"]["expect"]["value"] = 151.0
    svc = make_service(Fake())
    assert cli.run_demo(svc, "mixer", ex) == 1
    assert "expectation: FAIL" in capsys.readouterr().out


def test_cli_question_json(capsys):
    svc = make_service(Fake(reply="A balance says in = out."))
    assert cli.run_question(svc, "direct", "What is a balance?", None, as_json=True) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["mode"] == "direct" and r["answer"] == "A balance says in = out."


# --- demo page -----------------------------------------------------------------------------------


def test_demo_page_is_self_contained(serve):
    url, *_ = serve()
    with urllib.request.urlopen(url + "/", timeout=30) as r:
        page, headers = r.read().decode(), r.headers
    assert headers["Content-Type"].startswith("text/html")
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert "http://" not in page and "https://" not in page
    for sink in ("innerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in page  # model and passage text must stay text
    assert call(url, "/", {})[0] == 405


@pytest.mark.parametrize("examples", ["ui.json", "ui_t2.json"])
def test_demo_examples_are_answerable_requests(serve, examples):
    url, *_ = serve(ui_examples=str(ROOT / "examples" / examples))
    code, r = call(url, "/examples")
    assert code == 200 and {e["mode"] for e in r["examples"]} == {"direct", "grounded", "calculate"}
    for e in r["examples"]:
        assert e["label"] and e["question"]
        if e.get("request"):
            body = {k: e[k] for k in ("mode", "question", "request")}
            code, a = call(url, "/v1/answer", body)
            assert code == 200
            want = "infeasible" if e["label"].startswith("Impossible input") else None
            assert a["error_code"] == want, e["label"]


def test_examples_default_to_empty(serve):
    url, *_ = serve()
    assert call(url, "/examples") == (200, {"examples": []})


def test_both_api_configs_load():
    a, b = (load_api_config(ROOT / "configs" / f) for f in ("api.yaml", "api_t2.yaml"))
    assert a.port != b.port and a.log_path != b.log_path
    assert b.application == "configs/application_t2.yaml"
