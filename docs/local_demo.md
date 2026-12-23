# Local demo: web page, CLI and API (F6-02)

Everything runs on your machine. The server binds to `127.0.0.1` only (the config loader refuses
any other host), and nothing is sent anywhere.

## Prerequisites

- `make sync` (or `make sync-cpu`).
- The release bundle at `artifacts/releases/t1` (F5-02/F5-03) and the retrieval index at
  `artifacts/retrieval/t1` (F6-01: `uv run python -m cheme_slm.retrieval.ingest --config
  configs/application.yaml`, ~20 s). Without the index, `grounded` returns `retrieval_unavailable`.

## Web page

```bash
uv run python -m cheme_slm.api.main --config configs/api.yaml      # T1 (50M):  http://127.0.0.1:8765
uv run python -m cheme_slm.api.main --config configs/api_t2.yaml   # T2 (151M): http://127.0.0.1:8766
```

Open the address in a browser (from Windows too: WSL forwards localhost). The page is served by the
API below, from one file with no external resources. Pick a mode, type a question or click an
example (`examples/ui.json`), and press Enter. Each answer shows:

- a status line saying what was checked: computed by a tool, matched to a cited passage, or
  **not checked** (direct mode);
- tool results as tables, and the cited passages with title and license;
- "What happened behind this answer": the check that fired, what the model really wrote when a
  template replaced it, and the raw tool output.

**Showcase with T2:** `configs/api_t2.yaml` loads `examples/ui_t2.json`, 15 examples checked
with the T2 model on 2026-12-22 through this API: every one answers correctly (10 against
hand-worked values, 5 read). They cover pressure and temperature conversions, molar mass,
limiting reactant, asking for a missing input, typed requests (reactor, mixer, a rejected
negative flow), one grounded and four direct-mode questions. Questions outside these patterns
often fail: free-text mixer/splitter/fraction questions (the model invents inputs), vacuum
gauges, temperature differences in °F, and most free-text explanations. The full screen is in
`MODEL_CARD_T2.md` ("What works, and what doesn't").

Several examples send exact tool inputs, so the model only writes the explanation. Clear "Exact
tool inputs" to make the model read the question and write the tool request itself. T1 and T2 use
different ports, so both can run at once for a side-by-side comparison.

## Notebook (download from Hugging Face)

`notebooks/t2_inference.ipynb` downloads the public model `niket-sharma/ChemE-SLM-151M-SFT` to
`artifacts/hf/`, verifies it (checksums plus reference logits), loads it with
`configs/application_t2.yaml`, and asks the checked questions in every mode. It needs this
project's code: `uv run --with jupyter jupyter lab notebooks/t2_inference.ipynb`.

## CLI

```bash
# The four demo paths (examples/streams.json). Calculate demos check the tool result against
# the expected value (1e-9 relative), unit and balance residual; exit 0 only on PASS.
uv run python -m cheme_slm.application.cli --demo mixer
uv run python -m cheme_slm.application.cli --demo invalid     # expects error_code infeasible
uv run python -m cheme_slm.application.cli --demo grounded
uv run python -m cheme_slm.application.cli --demo direct

# The model writes the tool request itself from the question (shown, not checked)
uv run python -m cheme_slm.application.cli --demo mixer --nl

# Any question, any mode; --json prints the full AnswerResponse
uv run python -m cheme_slm.application.cli --mode grounded --question "What is a mass balance?"
uv run python -m cheme_slm.application.cli --request \
  '{"name": "splitter_balance", "arguments": {"basis": "molar", "unit": "kmol/h",
    "feed": {"toluene": 60, "xylene": 40}, "fractions": [0.25]}}'
```

`--device cpu|cuda|auto` (default auto). A CPU answer takes tens of seconds; the laptop GPU
takes about 1–3 s.

## API

```bash
uv run python -m cheme_slm.api.main --config configs/api.yaml        # http://127.0.0.1:8765
```

| Endpoint | Returns |
|---|---|
| `GET /` | the demo page |
| `GET /examples` | the page's example questions (`ui_examples` in the config) |
| `GET /health` | `{"status": "ok"}` |
| `GET /model-info` | model version, parameter count, generation defaults, modes, retrieval index (chunk count, hash, sources and licenses), limits |
| `POST /v1/answer` | the full `AnswerResponse` (answer, citations, passages, tool results, validation status, fallback, error code, usage) |

Request body: `{"mode": "direct" | "grounded" | "calculate", "question": "...", "request": {...}}`.
`request` is a typed calculate request `{"name": <tool>, "arguments": {...}}`, allowed only in
calculate mode.

```bash
curl -s localhost:8765/v1/answer -H 'Content-Type: application/json' \
  -d '{"mode": "calculate", "request": {"name": "mixer_balance", "arguments":
       {"basis": "mass", "unit": "kg/h", "inlets": [{"water": 90, "ethanol": 10},
       {"water": 20, "ethanol": 30}]}}}'
```

### Status codes

| Code | When | Body |
|---|---|---|
| 200 | the application answered, including its own structured rejections (`invalid_request`, `input_too_large` for a long question, `infeasible`, `invented_input`, ...) | `AnswerResponse`; check `error_code` and `validation_status` |
| 400 | the body is not JSON (`invalid_json`), not an object, lacks `mode`, or has unknown keys (`invalid_request`) | `{"error": {"code", "message"}}` |
| 413 | body larger than `max_body_bytes`; refused unread | same |
| 503 | more than `max_pending` requests already waiting (`overloaded`) | same |
| 504 | no answer within `timeout_s` (`timeout`) | same |
| 500 | unexpected failure (`internal_error`); no details are returned | same |

### Limits and concurrency (`configs/api.yaml`)

- One model worker thread runs every answer, so the GPU never serves two generations at once.
  At most `max_pending` requests wait; more get 503.
- `timeout_s` bounds how long a request waits. The in-flight generation is not interrupted (it
  is bounded by `max_new_tokens`); its late result is discarded.
- `max_body_bytes` (64 KiB) and the application's `max_question_chars` (4000) bound the input.

### Request log

Every request appends one line to `runs/api/requests.jsonl`: timestamp, request id, mode, HTTP
status, validation status, error code, **failure class** (`none`, `fallback`, an error code, or
`timeout` / `overloaded` / `input_too_large` / `invalid_json` / `internal_error`), prompt and
completion tokens, number of generations, latency and model version.

Question, typed request and answer text are logged **only** when `log_prompts: true` in
`configs/api.yaml`.

## What to expect from the 50M model

- **calculate** with a typed request is always right: the number comes from `chemverify`.
  The model's explanation is often replaced by the fixed template (`fallback: true`); the
  model's own text is kept in `model_output`.
- **calculate** from a bare question depends on the model writing a valid request. Invented
  inputs, malformed calls and missing data come back as error codes, never as guessed numbers.
- **grounded** answers always cite a passage that exists and are supported by it, but the
  passage may not be the most relevant one (lexical retrieval).
- **direct** answers are fluent but often factually wrong or repetitive. Treat them as a demo
  of the base model, not as advice.
