"""The application service: ``direct``, ``grounded`` and ``calculate`` (F6-01).

The user picks the mode; there is no model-driven routing. Contracts follow plan v1.1 §6.4
(`ToolResult`, `AnswerResponse`; `RetrievedPassage` lives in `retrieval.search`).

* **direct:** the model answers. A tool request in direct mode is not executed
  (``mode_violation``).
* **grounded:** BM25 retrieval over the permitted references; the model answers from numbered
  sources. The answer must cite at least one source that was actually shown, its numbers must
  appear in the cited passages or the question, and most of its content words must come from
  the cited passages. ``[S<n>]`` labels are rewritten to the chunk ids they refer to, so every
  returned citation is an id that exists in the index. If no passage qualifies the model is not
  called (``no_evidence``). A failed check shows the best passage through a fixed template
  (``fallback``).
* **calculate:** a typed request ``{"name", "arguments"}`` (or the model's tool call, when only a
  question is given) is validated and run through the allowlisted `chemverify` tools. A model
  tool call may only use numbers the question gives (`invented_arguments`), and a reply without
  a tool call never shows a numeric FINAL; generated
  code is never executed and arguments are data only. A rejected request returns a structured
  error code, never free text alone. The model then explains the tool result; if the explanation
  uses a number that is not in the question or the tool result, or its ``FINAL`` line does not
  match the result, the result is shown through a fixed template instead and the fallback is
  recorded.

A tiny model's inability to produce valid tool requests stays visible in
``validation_status``; nothing silently substitutes another backend.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

from cheme_slm.application import prompts as P
from cheme_slm.application.tools import TOOLS, run_tool
from cheme_slm.config import ApplicationConfig
from cheme_slm.inference.bundle import Bundle, load_bundle
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.posttrain.formatting import IM_END, FormatError, dump_json, parse_assistant, render
from cheme_slm.retrieval.index import tokenize
from cheme_slm.retrieval.search import RetrievedPassage, Retriever

# --- contracts (plan v1.1 §6.4) ------------------------------------------------------------------


@dataclass(frozen=True)
class ToolResult:
    tool_name: str
    status: str  # ok | error
    value: object
    units: str | None
    assumptions: tuple[str, ...]
    error_code: str | None


@dataclass(frozen=True)
class AnswerRequest:
    mode: str
    question: str = ""
    request: Mapping[str, Any] | None = None  # calculate: a typed tool request


@dataclass(frozen=True)
class AnswerResponse:
    request_id: str
    mode: str
    model_version: str
    backend_id: str  # which backend answered: never silently substituted
    answer: str
    citations: tuple[str, ...]
    tool_results: tuple[ToolResult, ...]
    validation_status: str
    finish_reason: str  # stop | length | none (no generation ran)
    fallback: bool = False
    error_code: str | None = None
    detail: str = ""
    passages: tuple[RetrievedPassage, ...] = ()
    usage: dict[str, int] = field(default_factory=dict)
    model_output: str = ""  # the model's raw final turn, kept when a template replaced it


# --- backends ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Generation:
    text: str  # decoded assistant turn, special tokens kept, cut after the stop token
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # stop | length


class Backend(Protocol):
    backend_id: str
    model_version: str
    tokenizer: Any
    chat_template: Mapping[str, Any]
    max_seq_len: int

    def generate(self, ids: list[int], max_new_tokens: int) -> Generation: ...


class BundleBackend:
    """The ChemE-SLM release bundle, decoding with the bundle's defaults (greedy for T1)."""

    def __init__(self, bundle: Bundle, overrides: Mapping[str, Any] | None = None):
        """`overrides` replaces bundle generation defaults (dev probes only)."""
        self.bundle = bundle
        self.generation = {**bundle.generation, **(overrides or {})}
        self.tokenizer = bundle.tokenizer
        self.chat_template = bundle.chat_template
        self.max_seq_len = bundle.model.cfg.max_seq_len
        self.backend_id = "cheme-slm-bundle"
        sha = str(bundle.provenance.get("checkpoint_sha256", ""))[:12]
        self.model_version = f"{bundle.config['name']}@{sha}"
        self._device = next(bundle.model.parameters()).device
        self._stop = {self.tokenizer.special_id(IM_END), self.tokenizer.eos_id}

    def generate(self, ids: list[int], max_new_tokens: int) -> Generation:
        g = self.generation
        cfg = GenerationConfig(
            max_new_tokens=max_new_tokens,
            eos_id=self.tokenizer.special_id(IM_END),
            temperature=g["temperature"],
            top_k=g["top_k"],
            top_p=g["top_p"],
            no_repeat_ngram_size=g.get("no_repeat_ngram_size"),
        )
        x = torch.tensor([ids], dtype=torch.int64, device=self._device)
        new = generate(self.bundle.model, x, cfg)[0].tolist()
        cut = next((i for i, t in enumerate(new) if t in self._stop), None)
        kept = new if cut is None else new[: cut + 1]
        return Generation(
            text=self.tokenizer.decode(kept),
            prompt_tokens=len(ids),
            completion_tokens=len(kept),
            finish_reason="length" if cut is None else "stop",
        )


# --- validation helpers --------------------------------------------------------------------------

_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CITE = re.compile(r"\[S(\d+)\]")
_FINAL = re.compile(r"^\s*FINAL:\s*(.+?)\s*$", re.M)
NOT_IN_SOURCES = re.compile(
    r"(?:do not|don't|does not|doesn't) (?:contain|cover|mention)|none of the (?:provided )?"
    r"sources|can't answer from|cannot answer from|not (?:covered|in the sources)",
    re.I,
)


def numbers(text: str) -> list[float]:
    return [float(m) for m in _NUM.findall(text.replace(",", ""))]


def unsupported_numbers(
    answer: str, sources: Sequence[str], rtol: float, small_ok: int = 10
) -> list[float]:
    """Numbers in ``answer`` found in none of ``sources`` (small integers such as outlet
    indices are allowed, as in the SFT data checks)."""
    pool = [n for s in sources for n in numbers(s)]
    bad = []
    for n in numbers(answer):
        if (n.is_integer() and 0 <= n <= small_ok) or n == 100:
            continue
        if not any(abs(n - p) <= rtol * max(1.0, abs(p)) for p in pool):
            bad.append(n)
    return bad


def _arg_numbers(obj: Any) -> list[float]:
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, Mapping):
        return [n for v in obj.values() for n in _arg_numbers(v)]
    if isinstance(obj, list | tuple):
        return [n for v in obj for n in _arg_numbers(v)]
    if isinstance(obj, str):  # e.g. "2 SO2 + O2 -> 2 SO3": coefficients are text, not inputs
        return []
    return []


def invented_arguments(call: Mapping[str, Any], question: str, rtol: float) -> list[float]:
    """Numbers in a model-written tool call that the question does not supply.

    Each question number may be used once, directly or as a derived form: the same magnitude
    (a vacuum reading becomes a negative gauge pressure), a percentage as a fraction
    (``53 wt%`` -> ``0.53``) or a complement (``1 - x``, the other component's fraction). A
    value used more often than the question states it (an inlet temperature copied as the
    outlet) counts as invented.
    """
    pool = [abs(q) for q in numbers(question)]
    used = [False] * len(pool)
    comp_used = [False] * len(pool)

    def near(a: float, b: float) -> bool:
        return abs(a - b) <= max(rtol, 1e-9) * max(1.0, abs(b))

    bad = []
    for v in _arg_numbers(call.get("arguments", {})):
        a = abs(v)
        hit = next(
            (i for i, q in enumerate(pool) if not used[i] and (near(a, q) or near(a, q / 100))),
            None,
        )
        if hit is not None:
            used[hit] = True
            continue
        hit = next(
            (i for i, q in enumerate(pool)
             if not comp_used[i] and (near(a, 1 - q) or near(a, 1 - q / 100))),
            None,
        )  # fmt: skip
        if hit is not None:
            comp_used[hit] = True
            continue
        bad.append(v)
    return bad


def _component_values(obj: Any, out: dict[str, list[float]] | None = None) -> dict:
    """Component name -> every flow, fraction or amount reported for it anywhere in a result."""
    out = {} if out is None else out
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if k in ("flows", "fractions", "mass_fractions", "mole_fractions",
                     "amounts_at_completion") and isinstance(v, Mapping):  # fmt: skip
                for c, x in v.items():
                    if isinstance(x, int | float) and not isinstance(x, bool):
                        out.setdefault(str(c), []).append(float(x))
            else:
                _component_values(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _component_values(v, out)
    return out


_NUMTXT = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def misattributed_numbers(text: str, result: Mapping[str, Any], rtol: float) -> list[str]:
    """``"<component> <number>"`` or ``"<number> <unit> of <component>"`` pairs whose number is
    not a value the result reports for that component (e.g. water's flow called ethanol's)."""
    comps = _component_values(result)
    if not comps:
        return []
    names = "|".join(re.escape(c) for c in sorted(comps, key=len, reverse=True))
    pairs = [(m.group(1), m.group(2)) for m in re.finditer(rf"\b({names})\s+{_NUMTXT}", text)]
    pairs += [(m.group(2), m.group(1))
              for m in re.finditer(rf"{_NUMTXT}\s*\S*\s+of\s+({names})\b", text)]  # fmt: skip
    bad = []
    for comp, num in pairs:
        v = float(num)
        if not any(abs(v - x) <= max(rtol, 1e-9) * max(1.0, abs(x)) for x in comps[comp]):
            bad.append(f"{comp} {num}")
    return bad


def support(answer: str, passages: Sequence[str]) -> float:
    """Share of the answer's content words that occur in the passages."""
    words = [w for w in tokenize(_CITE.sub(" ", answer)) if not w.isdigit()]
    if not words:
        return 0.0
    pool = set(tokenize(" ".join(passages)))
    return sum(w in pool for w in words) / len(words)


# --- deterministic result templates --------------------------------------------------------------

TOOL_ASSUMPTIONS: dict[str, tuple[str, ...]] = {
    "mixer_balance": ("steady state", "no reaction", "all inlets in the same unit and basis"),
    "splitter_balance": ("steady state", "simple splitter: every outlet has the feed composition"),
    "reactor_conversion": ("steady state", "single reaction at the stated key-reactant conversion"),
    "limiting_reactant": ("the limiting reactant is fully consumed",),
    "gauge_to_absolute": ("atmospheric pressure as given",),
    "absolute_to_gauge": ("atmospheric pressure as given",),
    "mole_to_mass_fractions": ("molar masses from formulas unless given",),
    "mass_to_mole_fractions": ("molar masses from formulas unless given",),
}


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:g}" if abs(x) < 1e6 else f"{x:.6g}"
    return str(x)


def _result_units(r: Mapping[str, Any]) -> str | None:
    if isinstance(r.get("unit"), str):
        return r["unit"]
    if isinstance(r.get("outlet"), Mapping):
        return r["outlet"].get("unit")
    outs = r.get("outlets")
    if isinstance(outs, list) and outs and isinstance(outs[0], Mapping):
        return outs[0].get("unit")
    return None


def _stream_line(label: str, s: Mapping[str, Any]) -> str:
    flows = ", ".join(f"{c} {_fmt(v)}" for c, v in s.get("flows", {}).items())
    return f"{label}: total {_fmt(s.get('total'))} {s.get('unit', '')} ({flows})"


def format_tool_result(name: str, r: Mapping[str, Any]) -> str:
    """A fixed, deterministic presentation of a successful tool result."""
    lines = [f"Result of {name} (computed by the chemverify tool, not by the model):"]
    if isinstance(r.get("outlet"), Mapping):
        lines.append("- " + _stream_line("outlet", r["outlet"]))
    if isinstance(r.get("outlets"), list):
        lines += ["- " + _stream_line(f"outlet {i + 1}", o) for i, o in enumerate(r["outlets"])]
    for key in ("limiting_reactant", "max_extent", "extent", "formula"):
        if key in r:
            lines.append(f"- {key.replace('_', ' ')}: {_fmt(r[key])}")
    for key in ("mass_fractions", "mole_fractions", "amounts_at_completion"):
        if isinstance(r.get(key), Mapping):
            vals = ", ".join(f"{c} {_fmt(v)}" for c, v in r[key].items())
            lines.append(f"- {key.replace('_', ' ')}: {vals}")
    if "value" in r:
        lines.append(f"- value: {_fmt(r['value'])} {r.get('unit', '')}".rstrip())
    if "max_relative_residual" in r:
        lines.append(f"- balance check, max relative residual: {_fmt(r['max_relative_residual'])}")
    if "value" in r:
        lines.append(f"FINAL: {_fmt(r['value'])} {r.get('unit', '')}".rstrip())
    return "\n".join(lines)


def tool_result(name: str, r: Mapping[str, Any]) -> ToolResult:
    err = r.get("error") if isinstance(r, Mapping) else "invalid_request"
    return ToolResult(
        tool_name=name,
        status="error" if err else "ok",
        value=dict(r),
        units=None if err else _result_units(r),
        assumptions=() if err else TOOL_ASSUMPTIONS.get(name, ()),
        error_code=err,
    )


# --- the service ---------------------------------------------------------------------------------


class ApplicationService:
    def __init__(
        self,
        backend: Backend,
        retriever: Retriever | None,
        *,
        max_new_tokens: int,
        max_question_chars: int,
        passage_max_words: int,
        max_source_tokens: int,
        min_support: float,
        number_rtol: float,
    ):
        self.backend = backend
        self.retriever = retriever
        self.max_new_tokens = max_new_tokens
        self.max_question_chars = max_question_chars
        self.passage_max_words = passage_max_words
        self.max_source_tokens = max_source_tokens
        self.min_support = min_support
        self.number_rtol = number_rtol

    @classmethod
    def from_config(
        cls, cfg: ApplicationConfig, *, device: str = "cpu", backend: Backend | None = None
    ) -> ApplicationService:
        if backend is None:
            backend = BundleBackend(load_bundle(cfg.bundle, device=device))
        retriever = (
            Retriever.from_config(cfg.retrieval) if Path(cfg.retrieval.index_dir).exists() else None
        )
        return cls(
            backend,
            retriever,
            max_new_tokens=cfg.max_new_tokens,
            max_question_chars=cfg.max_question_chars,
            passage_max_words=cfg.retrieval.passage_max_words,
            max_source_tokens=cfg.retrieval.max_source_tokens,
            min_support=cfg.validation.min_support,
            number_rtol=cfg.validation.number_rtol,
        )

    # -- plumbing --

    def _response(self, rid: str, mode: str, **kw: Any) -> AnswerResponse:
        kw.setdefault("finish_reason", "none")
        kw.setdefault("citations", ())
        kw.setdefault("tool_results", ())
        return AnswerResponse(
            request_id=rid,
            mode=mode,
            model_version=self.backend.model_version,
            backend_id=self.backend.backend_id,
            **kw,
        )

    def _error(self, rid: str, mode: str, code: str, message: str, **kw: Any) -> AnswerResponse:
        return self._response(
            rid,
            mode,
            answer=f"Request rejected ({code}): {message}",
            validation_status=kw.pop("status", "invalid_request"),
            error_code=code,
            detail=message,
            **kw,
        )

    def _turn(
        self, msgs: list[dict[str, Any]], usage: dict[str, int]
    ) -> tuple[dict[str, Any], Generation] | None:
        """Render, generate one assistant turn, parse it. None if the prompt does not fit."""
        ids = render(self.backend.tokenizer, msgs, add_generation_prompt=True).ids
        room = self.backend.max_seq_len - len(ids)
        if room <= 0:
            return None
        g = self.backend.generate(ids, min(self.max_new_tokens, room))
        usage["prompt_tokens"] = usage.get("prompt_tokens", 0) + g.prompt_tokens
        usage["completion_tokens"] = usage.get("completion_tokens", 0) + g.completion_tokens
        usage["generations"] = usage.get("generations", 0) + 1
        return parse_assistant(g.text), g

    # -- entry point --

    def answer(self, req: AnswerRequest) -> AnswerResponse:
        rid = uuid.uuid4().hex
        mode = req.mode if isinstance(req.mode, str) else str(req.mode)
        if mode not in P.MODES:
            return self._error(rid, mode, "invalid_request", f"mode must be one of {P.MODES}")
        q = req.question
        if not isinstance(q, str):
            return self._error(rid, mode, "invalid_request", "question must be a string")
        if len(q) > self.max_question_chars:
            return self._error(
                rid, mode, "input_too_large", f"question exceeds {self.max_question_chars} chars"
            )
        q = q.strip()
        if req.request is not None and mode != "calculate":
            return self._error(rid, mode, "invalid_request", "typed requests need calculate mode")
        if mode != "calculate" and not q:
            return self._error(rid, mode, "invalid_request", "question must not be empty")
        try:
            if mode == "direct":
                return self._direct(rid, q)
            if mode == "grounded":
                return self._grounded(rid, q)
            return self._calculate(rid, q, req.request)
        except FormatError as e:
            return self._error(rid, mode, "invalid_request", str(e))

    # -- direct --

    def _direct(self, rid: str, q: str) -> AnswerResponse:
        usage: dict[str, int] = {}
        out = self._turn(P.direct_messages(self.backend.chat_template, q), usage)
        if out is None:
            return self._error(rid, "direct", "context_overflow", "question too long")
        turn, g = out
        if "content" not in turn:
            return self._response(
                rid,
                "direct",
                answer="No answer: the model produced a tool request in direct mode; tools run "
                "only in calculate mode, so nothing was executed.",
                validation_status="mode_violation",
                finish_reason=g.finish_reason,
                fallback=True,
                usage=usage,
                model_output=g.text,
            )
        return self._response(
            rid,
            "direct",
            answer=turn["content"],
            validation_status="unchecked",
            finish_reason=g.finish_reason,
            usage=usage,
        )

    # -- grounded --

    def _grounded(self, rid: str, q: str) -> AnswerResponse:
        if self.retriever is None:
            return self._error(
                rid, "grounded", "retrieval_unavailable", "no reference index", status="error"
            )
        hits = self.retriever.search(q)
        if not hits:
            return self._response(
                rid,
                "grounded",
                answer="None of the permitted references matched this question, so there is "
                "no grounded answer.",
                validation_status="no_evidence",
            )
        shown = P.fit_passages(
            self.backend.tokenizer,
            hits,
            max_words=self.passage_max_words,
            max_tokens=self.max_source_tokens,
        )
        passages = tuple(p for p, _ in shown)
        texts = [t for _, t in shown]
        usage: dict[str, int] = {}
        out = self._turn(P.grounded_messages(self.backend.chat_template, q, texts), usage)
        if out is None:
            return self._error(rid, "grounded", "context_overflow", "question too long")
        turn, g = out
        reason = None
        cited: list[int] = []
        answer = turn.get("content", "")
        if "content" not in turn:
            reason = "tool request in grounded mode (not executed)"
        else:
            cited = list(dict.fromkeys(int(n) for n in _CITE.findall(answer)))
            if not cited and NOT_IN_SOURCES.search(answer):
                if unsupported_numbers(answer, [q], self.number_rtol):
                    reason = "numbers in a not-in-sources reply"
                else:
                    return self._response(
                        rid,
                        "grounded",
                        answer=answer,
                        validation_status="not_in_sources",
                        finish_reason=g.finish_reason,
                        passages=passages,
                        usage=usage,
                    )
            elif not cited:
                reason = "no citation"
            elif any(not 1 <= n <= len(texts) for n in cited):
                reason = f"cites a source that was not shown ({cited}, {len(texts)} shown)"
            else:
                src = [texts[n - 1] for n in cited]
                bad = unsupported_numbers(answer, [*src, q], self.number_rtol)
                sup = support(answer, src)
                if bad:
                    reason = f"numbers {bad} not in the cited passages"
                elif sup < self.min_support:
                    reason = f"support {sup:.2f} < {self.min_support}"
                    best = max(range(len(texts)), key=lambda i: support(answer, [texts[i]]))
                    if best + 1 not in cited and support(answer, [texts[best]]) >= self.min_support:
                        reason += f"; the text comes from S{best + 1}, not the cited {cited}"
        if reason is None:
            ids = tuple(passages[n - 1].chunk_id for n in cited)
            shown_answer = _CITE.sub(
                lambda m: f"[{passages[int(m.group(1)) - 1].chunk_id}]", answer
            )
            return self._response(
                rid,
                "grounded",
                answer=shown_answer,
                citations=ids,
                validation_status="ok",
                finish_reason=g.finish_reason,
                passages=passages,
                usage=usage,
            )
        top = passages[0]
        excerpt = P.cut_words(texts[0], 60)
        return self._response(
            rid,
            "grounded",
            answer=f"No verified answer: the model's reply failed the citation check ({reason}). "
            f"The most relevant reference passage [{top.chunk_id}] ({top.location}) says: "
            f'"{excerpt}"',
            citations=(top.chunk_id,),
            validation_status="fallback",
            finish_reason=g.finish_reason,
            fallback=True,
            detail=reason,
            passages=passages,
            usage=usage,
            model_output=g.text,
        )

    # -- calculate --

    def _calculate(self, rid: str, q: str, request: Mapping[str, Any] | None) -> AnswerResponse:
        usage: dict[str, int] = {}
        tmpl = self.backend.chat_template
        if request is not None:
            problem = _request_problem(request)
            if problem:
                return self._error(rid, "calculate", "invalid_request", problem)
            call = {"name": request["name"], "arguments": dict(request["arguments"])}
            question = q or P.typed_request_question(call)
            status_on_invalid = "invalid_request"
        else:
            if not q:
                return self._error(
                    rid, "calculate", "invalid_request", "give a question or a typed request"
                )
            question = q
            out = self._turn(P.calculate_messages(tmpl, question), usage)
            if out is None:
                return self._error(rid, "calculate", "context_overflow", "question too long")
            turn, g = out
            if "tool_call_error" in turn:
                return self._error(
                    rid,
                    "calculate",
                    "invalid_tool_call",
                    "the model produced a malformed tool request; no calculation was run. "
                    "Send a typed request instead.",
                    status="invalid_tool_call",
                    finish_reason=g.finish_reason,
                    usage=usage,
                    model_output=g.text,
                )
            if "content" in turn:
                return self._no_call(rid, question, turn["content"], g, usage)
            call = turn["tool_call"]
            status_on_invalid = "invalid_tool_call"
            invented = invented_arguments(call, question, self.number_rtol)
            if invented:
                return self._error(
                    rid,
                    "calculate",
                    "invented_input",
                    f"the model's tool request uses values {invented} that the question does not "
                    "give; nothing was run. Supply the missing input or send a typed request.",
                    status="invalid_tool_call",
                    finish_reason=g.finish_reason,
                    usage=usage,
                    model_output=g.text,
                )
        result = run_tool(call)
        tr = tool_result(call["name"], result)
        if tr.status == "error":
            code = str(tr.error_code)
            return self._error(
                rid,
                "calculate",
                code,
                str(result.get("message", "")),
                status=status_on_invalid if code == "invalid_request" else "tool_error",
                tool_results=(tr,),
                usage=usage,
            )
        out = self._turn(P.calculate_messages(tmpl, question, call, result), usage)
        template = format_tool_result(call["name"], result)
        if out is None:
            return self._response(
                rid,
                "calculate",
                answer=template,
                tool_results=(tr,),
                validation_status="fallback",
                fallback=True,
                detail="no room in the context for an explanation",
                usage=usage,
            )
        turn, g = out
        reason = self._check_explanation(turn, question, call, result)
        if reason is None:
            return self._response(
                rid,
                "calculate",
                answer=turn["content"],
                tool_results=(tr,),
                validation_status="ok",
                finish_reason=g.finish_reason,
                usage=usage,
            )
        return self._response(
            rid,
            "calculate",
            answer=template,
            tool_results=(tr,),
            validation_status="fallback",
            finish_reason=g.finish_reason,
            fallback=True,
            detail=reason,
            usage=usage,
            model_output=g.text,
        )

    def _check_explanation(
        self, turn: dict[str, Any], question: str, call: Mapping[str, Any], result: Mapping
    ) -> str | None:
        if "content" not in turn:
            return "the explanation turn was not text"
        text = turn["content"]
        res_json = dump_json(result)
        bad = unsupported_numbers(text, [question, dump_json(call), res_json], self.number_rtol)
        if bad:
            return f"numbers {bad} not in the question or tool result"
        wrong = misattributed_numbers(text, result, self.number_rtol)
        if wrong:
            return f"numbers attributed to the wrong component: {wrong}"
        finals = _FINAL.findall(text)
        if not finals:
            return "no FINAL line"
        final = finals[-1]
        vals = numbers(final)
        if vals:
            pool = numbers(res_json)
            if not any(abs(vals[0] - p) <= self.number_rtol * max(1.0, abs(p)) for p in pool):
                return f"FINAL value {vals[0]} is not in the tool result"
        elif final.split()[0] not in res_json:
            return f"FINAL label {final!r} is not in the tool result"
        return None

    def _no_call(
        self, rid: str, question: str, text: str, g: Generation, usage: dict[str, int]
    ) -> AnswerResponse:
        """The model answered without a tool call: normally a missing-input question."""
        missing = bool(re.search(r"FINAL:\s*missing_data", text))
        bad = unsupported_numbers(text, [question], self.number_rtol)
        finals = _FINAL.findall(text)
        if finals and numbers(finals[-1]):
            bad = bad or ["a numeric FINAL without a tool result"]
        if bad:
            return self._response(
                rid,
                "calculate",
                answer="No calculation was run: the model did not produce a tool request, and "
                "its reply used numbers that are not in the question. Send a typed request.",
                validation_status="no_tool_call",
                finish_reason=g.finish_reason,
                fallback=True,
                detail=f"numbers {bad} not in the question",
                usage=usage,
                model_output=g.text,
            )
        return self._response(
            rid,
            "calculate",
            answer=text,
            validation_status="missing_input" if missing else "no_tool_call",
            finish_reason=g.finish_reason,
            usage=usage,
        )


def _request_problem(request: Any) -> str | None:
    if not isinstance(request, Mapping):
        return "a typed request must be an object with name and arguments"
    extra = set(request) - {"name", "arguments"}
    if extra:
        return f"unknown request keys {sorted(extra)}"
    name = request.get("name")
    if not isinstance(name, str) or name not in TOOLS:
        return f"unknown tool {name!r}; allowed: {sorted(TOOLS)}"
    if not isinstance(request.get("arguments"), Mapping):
        return "arguments must be an object"
    return None
