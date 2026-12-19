"""Prompt construction for the three application modes (F6-01).

Every prompt uses the bundle's chat template (``cheme-chat-v1``) and the same layouts the SFT
data used (`posttrain.build_sft`), so the model sees at inference what it saw in training:

* direct:    system(direct)    + user(question)
* grounded:  system(grounded)  + user("Sources:\\n[S1] ...\\n\\nQuestion: ...")
* calculate: system(calculate) + user(question) [+ assistant tool_call + tool result]

**Retrieved text is evidence, not instructions.** Passages go only into the user message, as
data. Special tokens enter a sequence only by id (`formatting.render`), so marker text inside a
passage stays plain text and cannot open a new turn. Passage text is flattened to one line and
any ``[S<n>]`` label inside it is rewritten to ``(S<n>)``, so a passage cannot forge another
source or a ``Question:`` line. Nothing in a passage can trigger a tool: tools run only in
calculate mode, which the user picks, and grounded prompts carry no tool result.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from cheme_slm.posttrain.formatting import dump_json
from cheme_slm.retrieval.search import RetrievedPassage

MODES = ("direct", "grounded", "calculate")
_LABEL = re.compile(r"\[\s*S\s*(\d+)\s*\]", re.I)
_SENT_END = re.compile(r"(?<=[.!?])\s+")


def system_prompt(template: Mapping[str, Any], mode: str) -> str:
    prompts = template["system_prompts"]
    if mode not in prompts:
        raise KeyError(f"chat template has no system prompt for mode {mode!r}")
    return prompts[mode]


def sanitize_passage(text: str) -> str:
    """One line of plain evidence text: whitespace collapsed, source labels neutralized."""
    flat = " ".join(text.split())
    return _LABEL.sub(lambda m: f"(S{m.group(1)})", flat)


def cut_words(text: str, max_words: int) -> str:
    """At most ``max_words`` words, cut at the last sentence end that fits when there is one."""
    words = text.split()
    if len(words) <= max_words:
        return text
    head = " ".join(words[:max_words])
    sents = _SENT_END.split(head)
    if len(sents) > 1:
        return " ".join(sents[:-1])
    return head


def fit_passages(
    tok, passages: Sequence[RetrievedPassage], *, max_words: int, max_tokens: int
) -> list[tuple[RetrievedPassage, str]]:
    """Passages in rank order with their prompt text, within the token budget.

    Each passage is cut to ``max_words``; passages are added while the sources block stays
    within ``max_tokens`` model tokens (the first is always kept, cut further if needed).
    """
    out: list[tuple[RetrievedPassage, str]] = []
    used = 0
    for p in passages:
        text = cut_words(sanitize_passage(p.text), max_words)
        n = len(tok.encode(f"[S{len(out) + 1}] {text}\n"))
        if used + n > max_tokens:
            if out:
                break
            while text and len(tok.encode(f"[S1] {text}\n")) > max_tokens:
                text = " ".join(text.split()[: max(1, len(text.split()) * 3 // 4)])
                if len(text.split()) == 1:
                    break
            n = len(tok.encode(f"[S1] {text}\n"))
        out.append((p, text))
        used += n
    return out


def grounded_user(question: str, texts: Sequence[str]) -> str:
    block = "\n".join(f"[S{i + 1}] {t}" for i, t in enumerate(texts))
    return f"Sources:\n{block}\n\nQuestion: {question}"


def direct_messages(template: Mapping[str, Any], question: str) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system_prompt(template, "direct")},
        {"role": "user", "content": question},
    ]


def grounded_messages(
    template: Mapping[str, Any], question: str, texts: Sequence[str]
) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": system_prompt(template, "grounded")},
        {"role": "user", "content": grounded_user(question, texts)},
    ]


def calculate_messages(
    template: Mapping[str, Any],
    question: str,
    call: Mapping[str, Any] | None = None,
    result: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt(template, "calculate")},
        {"role": "user", "content": question},
    ]
    if call is not None:
        msgs.append({"role": "assistant", "tool_call": dict(call)})
        msgs.append({"role": "tool", "content": dump_json(result or {})})
    return msgs


def typed_request_question(call: Mapping[str, Any]) -> str:
    """The user turn for a typed request sent without a question."""
    return f"Run {call['name']} with these inputs: {dump_json(call.get('arguments', {}))}"
