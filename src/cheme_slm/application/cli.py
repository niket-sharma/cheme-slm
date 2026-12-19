"""Command-line front end for the application (F6-02).

    uv run python -m cheme_slm.application.cli --demo mixer
    uv run python -m cheme_slm.application.cli --mode grounded --question "What is a mass balance?"
    uv run python -m cheme_slm.application.cli --mode calculate --request '{"name": ...}'

Demos come from `examples/streams.json`. A calculate demo sends its typed request and checks
the tool result against the demo's ``expect`` (value within 1e-9 relative, unit, balance
residual bound, or the expected error code); the exit code is 0 only if the check passes.
``--nl`` sends only the demo's question, so the model has to write the tool request itself
(shown, never required to pass). ``--question`` runs exit 0 unless the service rejected the
request (exit 2).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cheme_slm.application.service import AnswerRequest, AnswerResponse, ApplicationService
from cheme_slm.config import load_application_config

DEFAULT_EXAMPLES = "examples/streams.json"
VALUE_RTOL = 1e-9


def show(resp: AnswerResponse) -> None:
    print(f"mode: {resp.mode}   model: {resp.model_version}   backend: {resp.backend_id}")
    print(f"validation: {resp.validation_status}" + ("  (fallback)" if resp.fallback else ""))
    if resp.error_code:
        print(f"error_code: {resp.error_code}")
    if resp.detail:
        print(f"detail: {resp.detail}")
    print("--- answer ---")
    print(resp.answer)
    if resp.citations:
        print("--- citations ---")
        for c in resp.citations:
            p = next((p for p in resp.passages if p.chunk_id == c), None)
            print(f"{c}  {p.title!r} ({p.license})" if p else c)
    for tr in resp.tool_results:
        print(f"--- tool {tr.tool_name}: {tr.status} ---")
        print(json.dumps(tr.value, indent=2))
    if resp.fallback and resp.model_output:
        print("--- model output (replaced by the template) ---")
        print(resp.model_output)
    if resp.usage:
        print(f"usage: {resp.usage}")


def _get(obj: Any, path: Sequence[Any]) -> Any:
    for k in path:
        obj = obj[k]
    return obj


def _unit(obj: Any, path: Sequence[Any]) -> str | None:
    """The nearest ``unit`` key on the path to the expected value, deepest first."""
    nodes = [obj]
    for k in path[:-1]:
        nodes.append(nodes[-1][k])
    for n in reversed(nodes):
        if isinstance(n, Mapping) and isinstance(n.get("unit"), str):
            return n["unit"]
    return None


def check_expectation(resp: AnswerResponse, expect: Mapping[str, Any]) -> list[str]:
    """Problems with the response against a demo's ``expect`` block; empty means PASS."""
    if "error_code" in expect:
        if resp.error_code != expect["error_code"]:
            return [f"expected error_code {expect['error_code']!r}, got {resp.error_code!r}"]
        return []
    if resp.error_code is not None:
        return [f"unexpected error {resp.error_code}: {resp.detail}"]
    if not resp.tool_results or resp.tool_results[0].status != "ok":
        return ["no successful tool result"]
    value = resp.tool_results[0].value
    problems = []
    try:
        got = float(_get(value, expect["path"]))
    except (KeyError, IndexError, TypeError, ValueError):
        return [f"path {expect['path']} not in the tool result"]
    want = float(expect["value"])
    if not math.isclose(got, want, rel_tol=VALUE_RTOL, abs_tol=0.0):
        problems.append(f"value {got} != expected {want}")
    if "unit" in expect and _unit(value, expect["path"]) != expect["unit"]:
        problems.append(f"unit {_unit(value, expect['path'])!r} != {expect['unit']!r}")
    if "max_relative_residual" in expect:
        res = value.get("max_relative_residual")
        if not isinstance(res, int | float) or res > expect["max_relative_residual"]:
            problems.append(f"balance residual {res} > {expect['max_relative_residual']}")
    return problems


def run_demo(
    service: ApplicationService, name: str, examples: Mapping[str, Any], *, nl: bool = False
) -> int:
    demos = examples["demos"]
    if name not in demos:
        print(f"unknown demo {name!r}; choose from {sorted(demos)}")
        return 2
    d = demos[name]
    if "request" in d:
        req = AnswerRequest(
            mode="calculate", question=d["question"], request=None if nl else d["request"]
        )
    else:
        req = AnswerRequest(mode=name if name in ("direct", "grounded") else "direct",
                            question=d["question"])  # fmt: skip
    print(f"demo: {name}\nquestion: {req.question}")
    if req.request is not None:
        print(f"request: {json.dumps(req.request)}")
    resp = service.answer(req)
    show(resp)
    if "expect" not in d or nl:
        print("expectation: none (shown only)")
        return 0
    problems = check_expectation(resp, d["expect"])
    print("expectation: " + ("PASS" if not problems else "FAIL: " + "; ".join(problems)))
    return 0 if not problems else 1


def run_question(
    service: ApplicationService,
    mode: str,
    question: str,
    request: Mapping[str, Any] | None,
    *,
    as_json: bool = False,
) -> int:
    resp = service.answer(AnswerRequest(mode=mode, question=question, request=request))
    if as_json:
        print(json.dumps(dataclasses.asdict(resp), indent=2, ensure_ascii=False))
    else:
        show(resp)
    return 0 if resp.error_code is None else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ChemE-SLM application CLI")
    ap.add_argument("--config", default="configs/application.yaml")
    ap.add_argument("--examples", default=DEFAULT_EXAMPLES)
    ap.add_argument("--device", default="auto", help="cpu | cuda | auto")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", help="a demo name from the examples file")
    g.add_argument("--question", help="a question (use with --mode)")
    g.add_argument("--request", help="a typed calculate request as JSON")
    ap.add_argument("--mode", choices=["direct", "grounded", "calculate"], default="direct")
    ap.add_argument("--nl", action="store_true", help="demo: send only the question")
    ap.add_argument("--json", action="store_true", help="print the response as JSON")
    args = ap.parse_args(argv)

    device = args.device
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    service = ApplicationService.from_config(load_application_config(args.config), device=device)
    if args.demo:
        examples = json.loads(Path(args.examples).read_text())
        return run_demo(service, args.demo, examples, nl=args.nl)
    if args.request:
        try:
            request = json.loads(args.request)
        except ValueError as e:
            print(f"--request is not valid JSON: {e}")
            return 2
        return run_question(service, "calculate", args.question or "", request,
                            as_json=args.json)  # fmt: skip
    return run_question(service, args.mode, args.question, None, as_json=args.json)


if __name__ == "__main__":
    raise SystemExit(main())
