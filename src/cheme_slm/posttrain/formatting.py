"""The versioned chat format and its loss mask (F5-01, SPEC §5.3).

Format ``cheme-chat-v1``. Each message is::

    <|im_start|>{role}\\n{body}<|im_end|>\\n

with ``role`` one of ``system``, ``user``, ``assistant``, ``tool``. An assistant message has
either text ``content`` or a ``tool_call`` (a JSON object rendered as
``<|tool_call|>{json}<|/tool_call|>``). A tool message carries the tool's JSON result as
``<|tool_result|>{json}<|/tool_result|>``. A training conversation ends with an assistant
message followed by ``<|endoftext|>``.

**Loss mask:** only assistant bodies, their closing ``<|im_end|>`` and the final EOS are
targets. System, user and tool text, role headers and padding are never trained on.

Special tokens are inserted by id, never parsed out of text: the tokenizer encodes a literal
``<|im_start|>`` typed by a user as plain bytes, so message text cannot forge a turn boundary.
Segments are encoded separately, the same way at training and at inference.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from cheme_slm.contracts import EOS_TOKEN

CHAT_FORMAT_VERSION = "cheme-chat-v1"
ROLES = ("system", "user", "assistant", "tool")
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL, TOOL_CALL_END = "<|tool_call|>", "<|/tool_call|>"
TOOL_RESULT, TOOL_RESULT_END = "<|tool_result|>", "<|/tool_result|>"


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...
    def special_id(self, token: str) -> int: ...


class FormatError(ValueError):
    pass


@dataclass(frozen=True)
class Rendered:
    ids: list[int]
    mask: list[bool]  # mask[i]: token i is a training target

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.mask):
            raise FormatError("ids and mask lengths differ")


def _plain(obj: Any) -> Any:
    if isinstance(obj, float) and obj.is_integer() and abs(obj) < 1e15:
        return int(obj)
    if isinstance(obj, Mapping):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_plain(v) for v in obj]
    return obj


def dump_json(obj: Any) -> str:
    """JSON for tool calls and results as the model sees and writes it.

    Keys keep their insertion order (``name`` before ``arguments``; arguments in the order a
    request states them), and whole-number floats print as integers (``366``, not ``366.0``),
    so the model copies numbers exactly as the user wrote them.
    """
    return json.dumps(_plain(obj), separators=(", ", ": "), ensure_ascii=False)


def validate_messages(messages: Sequence[Mapping[str, Any]], *, for_training: bool) -> None:
    if not messages:
        raise FormatError("empty conversation")
    for i, m in enumerate(messages):
        role = m.get("role")
        if role not in ROLES:
            raise FormatError(f"message {i}: unknown role {role!r}")
        if role == "system" and i != 0:
            raise FormatError("a system message may only come first")
        has_text, has_call = "content" in m, "tool_call" in m
        if role == "assistant":
            if has_text == has_call:
                raise FormatError(f"message {i}: assistant needs exactly one of content/tool_call")
        elif has_call or not has_text:
            raise FormatError(f"message {i}: {role} needs content and no tool_call")
        if role == "tool" and (i == 0 or "tool_call" not in messages[i - 1]):
            raise FormatError(f"message {i}: a tool result must follow an assistant tool_call")
    if for_training and messages[-1]["role"] != "assistant":
        raise FormatError("a training conversation must end with an assistant message")
    if for_training and "tool_call" in messages[-1]:
        raise FormatError("a training conversation must end with an assistant answer")


def _body(tok: Tokenizer, m: Mapping[str, Any]) -> list[int]:
    if "tool_call" in m:
        return [tok.special_id(TOOL_CALL), *tok.encode(dump_json(m["tool_call"])),
                tok.special_id(TOOL_CALL_END)]  # fmt: skip
    if m["role"] == "tool":
        return [tok.special_id(TOOL_RESULT), *tok.encode(m["content"]),
                tok.special_id(TOOL_RESULT_END)]  # fmt: skip
    return tok.encode(m["content"])


def render(
    tok: Tokenizer,
    messages: Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = False,
) -> Rendered:
    """Token ids and the per-token target mask for a conversation.

    With ``add_generation_prompt`` the conversation is a prompt: it is followed by the
    assistant header and no EOS, and nothing is a target.
    """
    validate_messages(messages, for_training=not add_generation_prompt)
    start, end = tok.special_id(IM_START), tok.special_id(IM_END)
    newline = tok.encode("\n")
    ids: list[int] = []
    mask: list[bool] = []

    def put(seq: Sequence[int], target: bool) -> None:
        ids.extend(seq)
        mask.extend([target] * len(seq))

    for m in messages:
        train = m["role"] == "assistant" and not add_generation_prompt
        put([start, *tok.encode(m["role"] + "\n")], False)
        put(_body(tok, m), train)
        put([end], train)
        put(newline, False)
    if add_generation_prompt:
        put([start, *tok.encode("assistant\n")], False)
    else:
        put([tok.special_id(EOS_TOKEN)], True)
    return Rendered(ids, mask)


def render_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Human-readable rendering for reports and debugging (not used for training)."""
    out = []
    for m in messages:
        if "tool_call" in m:
            body = f"{TOOL_CALL}{dump_json(m['tool_call'])}{TOOL_CALL_END}"
        elif m["role"] == "tool":
            body = f"{TOOL_RESULT}{m['content']}{TOOL_RESULT_END}"
        else:
            body = m["content"]
        out.append(f"{IM_START}{m['role']}\n{body}{IM_END}")
    return "\n".join(out)


_CALL_RE = re.compile(re.escape(TOOL_CALL) + r"(.*?)" + re.escape(TOOL_CALL_END), re.S)


def parse_assistant(text: str) -> dict[str, Any]:
    """Split generated assistant text into ``{"content": ...}`` or ``{"tool_call": {...}}``.

    The text is what the model produced after the assistant header, decoded with special
    tokens kept, and cut at ``<|im_end|>``. A malformed tool call becomes
    ``{"tool_call_error": raw}`` so callers can count invalid requests.
    """
    text = text.split(IM_END, 1)[0].split(EOS_TOKEN, 1)[0]
    if TOOL_CALL in text:
        m = _CALL_RE.search(text)
        raw = m.group(1) if m else text.split(TOOL_CALL, 1)[1]
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            return {"tool_call_error": raw}
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return {"tool_call_error": raw}
        if not isinstance(call.get("arguments", {}), dict):
            return {"tool_call_error": raw}
        return {"tool_call": call}
    return {"content": text.strip()}
