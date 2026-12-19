"""Generate from a release bundle (F5-02).

``uv run python -m cheme_slm.inference.cli --bundle artifacts/releases/t1 --prompt '...'``

The prompt is rendered in the bundle's chat format with the system prompt of ``--mode``
(default ``direct``) and the model answers one assistant turn. Tool calls are printed but never
executed here: tools, retrieval and the full modes are the application's job (F6-01). ``--raw``
skips the chat format and continues the prompt as plain text.
"""

from __future__ import annotations

import argparse
import sys

import torch

from cheme_slm.contracts import EOS_TOKEN
from cheme_slm.inference.bundle import Bundle, BundleError, chat_prompt_ids, load_bundle
from cheme_slm.inference.generate import GenerationConfig, generate
from cheme_slm.posttrain.formatting import IM_END, dump_json, parse_assistant


def prompt_ids(b: Bundle, prompt: str, *, mode: str, raw: bool = False) -> list[int]:
    if raw:
        return b.tokenizer.encode(prompt)
    return chat_prompt_ids(b.tokenizer, b.chat_template, prompt, mode)


def complete(
    b: Bundle,
    prompt: str,
    *,
    mode: str = "direct",
    raw: bool = False,
    max_new_tokens: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    seed: int | None = None,
) -> str:
    """One completion; unset settings fall back to the bundle's generation defaults."""
    d = b.generation
    ids = prompt_ids(b, prompt, mode=mode, raw=raw)
    if len(ids) >= b.model.cfg.max_seq_len:
        raise BundleError(f"prompt is {len(ids)} tokens; context is {b.model.cfg.max_seq_len}")
    tok = b.tokenizer
    stop = tok.eos_id if raw else tok.special_id(IM_END)
    gen = GenerationConfig(
        max_new_tokens=max_new_tokens if max_new_tokens is not None else d["max_new_tokens"],
        eos_id=stop,
        temperature=temperature if temperature is not None else d["temperature"],
        top_k=top_k if top_k is not None else d["top_k"],
        top_p=top_p if top_p is not None else d["top_p"],
        no_repeat_ngram_size=d.get("no_repeat_ngram_size"),
    )
    device = next(b.model.parameters()).device
    rng = None
    if seed is not None:
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
    x = torch.tensor([ids], dtype=torch.int64, device=device)
    new = generate(b.model, x, gen, generator=rng)[0].tolist()
    stops = {stop, tok.eos_id}
    cut = next((i for i, t in enumerate(new) if t in stops), len(new))
    text = tok.decode(new[: cut + 1] if cut < len(new) else new)
    if raw:
        return text.split(EOS_TOKEN, 1)[0]
    turn = parse_assistant(text)
    if "tool_call" in turn:
        return f"[tool call, not executed here] {dump_json(turn['tool_call'])}"
    if "tool_call_error" in turn:
        return f"[malformed tool call] {turn['tool_call_error']}"
    return turn["content"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate from a ChemE-SLM release bundle.")
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--mode", default="direct", help="system prompt: direct|calculate|grounded")
    ap.add_argument("--raw", action="store_true", help="plain-text continuation, no chat format")
    ap.add_argument("--max-new-tokens", type=int)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    args = ap.parse_args(argv)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        b = load_bundle(args.bundle, device=device)
        text = complete(
            b,
            args.prompt,
            mode=args.mode,
            raw=args.raw,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
    except BundleError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
