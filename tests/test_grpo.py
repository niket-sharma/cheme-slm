"""F9-01: GRPO rewards, advantages and the update (tiny models on CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from cheme_slm.application.tools import run_tool
from cheme_slm.config import ConfigError, GrpoRewards, load_grpo_config
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.model import Decoder
from cheme_slm.posttrain import grpo
from cheme_slm.posttrain.build_sft import SYSTEM
from cheme_slm.posttrain.formatting import TOOL_CALL, TOOL_CALL_END, dump_json
from cheme_slm.tokenization.adapter import ChemeTokenizer
from cheme_slm.train import checkpoint as ckpt

ROOT = Path(__file__).resolve().parents[1]
TOK_DIR = ROOT / "artifacts" / "tokenizer"
R = GrpoRewards(correct=1.0, wrong_result=0.3, rejected_call=0.1, no_call=0.0,
                missing_ok=1.0, missing_wrong=0.0)  # fmt: skip

Q = "Stream 1 is 90 kg/h and stream 2 is 30 kg/h of water. What is the mixed flow?"
CALL = {
    "name": "mixer_balance",
    "arguments": {"basis": "mass", "unit": "kg/h", "inlets": [{"water": 90}, {"water": 30}]},
}
MISSING_Q = "A storage tank is at 385 kPa absolute. What will its gauge read?"


def _calc_prompt() -> grpo.Prompt:
    msgs = ({"role": "system", "content": SYSTEM["calculate"]}, {"role": "user", "content": Q})
    return grpo.Prompt("c1", "calculation", "mixer", msgs, CALL, run_tool(CALL))


def _missing_prompt() -> grpo.Prompt:
    msgs = ({"role": "system", "content": SYSTEM["calculate"]},
            {"role": "user", "content": MISSING_Q})  # fmt: skip
    return grpo.Prompt("m1", "missing_input", "missing_abs", msgs, None, None)


def _call_text(call) -> str:
    return f"{TOOL_CALL}{dump_json(call)}{TOOL_CALL_END}<|im_end|>"


def _r(p, text):
    return grpo.reward(p, text, R, 1e-6, 1e-4)


# --- rewards (hand-worked) -----------------------------------------------------------------------


def test_reference_call_is_correct_and_the_tool_result_is_hand_checked():
    assert run_tool(CALL)["outlet"]["total"] == 120  # 90 + 30
    assert _r(_calc_prompt(), _call_text(CALL)) == (1.0, "correct")


def test_swapped_inlets_give_the_same_result_and_count_as_correct():
    swapped = {**CALL, "arguments": {**CALL["arguments"], "inlets": [{"water": 30}, {"water": 90}]}}
    assert _r(_calc_prompt(), _call_text(swapped)) == (1.0, "correct")


def test_wrong_tool_with_question_numbers_is_a_wrong_result():
    # A valid call on the question's own numbers that computes 90 - 30, not the mix.
    call = {"name": "temperature_difference",
            "arguments": {"unit": "degC", "t_hot": {"value": 90, "unit": "degC"},
                          "t_cold": {"value": 30, "unit": "degC"}}}  # fmt: skip
    res = run_tool(call)
    assert "error" not in res
    assert _r(_calc_prompt(), _call_text(call)) == (0.3, "wrong_result")


def test_invented_number_is_rejected_before_the_tool_runs():
    bad = {**CALL, "arguments": {**CALL["arguments"], "inlets": [{"water": 90}, {"water": 35}]}}
    assert _r(_calc_prompt(), _call_text(bad)) == (0.1, "invented_input")


def test_tool_error_and_malformed_call_and_plain_text():
    err = {"name": "mixer_balance", "arguments": {"basis": "mass", "unit": "kg/h", "inlets": []}}
    assert "error" in run_tool(err)
    assert _r(_calc_prompt(), _call_text(err)) == (0.1, "tool_error")
    assert _r(_calc_prompt(), f"{TOOL_CALL}{{not json{TOOL_CALL_END}") == (0.0, "malformed_call")
    assert _r(_calc_prompt(), "The mixed flow is 120 kg/h.\nFINAL: 120 kg/h") == (0.0, "no_call")
    text = "The second flow is missing.\nFINAL: missing_data"
    assert _r(_calc_prompt(), text) == (0.0, "declined")


def test_missing_input_rewards_only_asking_without_inventing():
    p = _missing_prompt()
    ok = ("A gauge reads absolute minus atmospheric pressure, and the atmospheric pressure was "
          "not given. Please provide it.\nFINAL: missing_data")  # fmt: skip
    assert _r(p, ok) == (1.0, "asked_for_input")
    invented = "Assuming 101.325 kPa atmospheric, it is missing.\nFINAL: missing_data"
    assert _r(p, invented) == (0.0, "other_text")
    numeric = "It reads 283.675 kPa.\nFINAL: 283.675 kPa"
    assert _r(p, numeric) == (0.0, "other_text")
    call = {"name": "absolute_to_gauge", "arguments": {"absolute": {"value": 385, "unit": "kPa"}}}
    assert _r(p, _call_text(call)) == (0.0, "called_tool")


def test_results_match_is_structural_with_relative_tolerance():
    assert grpo.results_match({"a": [1.0, {"b": "x"}]}, {"a": [1.00001, {"b": "x"}]}, 1e-4)
    assert not grpo.results_match({"a": 1.0}, {"a": 1.01}, 1e-4)
    assert not grpo.results_match({"a": 1}, {"a": 1, "b": 2}, 1e-4)
    assert not grpo.results_match([1, 2], [1, 2, 3], 1e-4)
    assert not grpo.results_match({"a": "x"}, {"a": "y"}, 1e-4)
    assert not grpo.results_match(True, 1, 1e-4)


def test_load_prompts_keeps_only_reachable_references(tmp_path):
    sys_c = {"role": "system", "content": SYSTEM["calculate"]}

    def calc(i, q, call, result):
        return {"id": i, "category": "calculation", "family": "mixer", "messages": [
            sys_c, {"role": "user", "content": q}, {"role": "assistant", "tool_call": call},
            {"role": "tool", "content": dump_json(result)},
            {"role": "assistant", "content": "x\nFINAL: 1"}]}  # fmt: skip

    err = {"name": "mixer_balance", "arguments": {"basis": "mass", "unit": "kg/h", "inlets": []}}
    invented = {**CALL, "arguments": {**CALL["arguments"], "inlets": [{"water": 7}]}}
    rows = [
        calc("ok", Q, CALL, run_tool(CALL)),
        calc("err", Q, err, run_tool(err)),
        calc("inv", Q, invented, run_tool(invented)),
        calc("stale", Q, CALL, {"outlet": {"total": 999}}),
        {
            "id": "m",
            "category": "missing_input",
            "family": "f",
            "messages": [
                sys_c,
                {"role": "user", "content": MISSING_Q},
                {"role": "assistant", "content": "Please give it.\nFINAL: missing_data"},
            ],
        },  # fmt: skip
        {"id": "g", "category": "grounded", "messages": []},
    ]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    ps, dropped = grpo.load_prompts(path, ["calculation", "missing_input"], 1e-6)
    assert [p.id for p in ps] == ["ok", "m"]
    assert sum(dropped.values()) == 3
    assert ps[0].messages[1]["content"] == Q and len(ps[0].messages) == 2


# --- GRPO mechanics ------------------------------------------------------------------------------


def test_group_advantages_normalize_within_group_and_skip_constant_groups():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.3, 0.3, 0.3, 0.3]])
    adv, active = grpo.group_advantages(r)
    assert active.tolist() == [True, False]
    assert torch.allclose(adv[0], torch.tensor([1.0, -1.0, -1.0, 1.0]), atol=1e-4)
    assert adv[1].abs().sum() == 0


def test_completion_mask_keeps_tokens_through_the_first_stop():
    new = torch.tensor([[5, 6, 9, 9, 9], [5, 7, 8, 4, 3], [9, 1, 9, 1, 1]])
    m = grpo.completion_mask(new, [9])
    assert m.tolist() == [[True, True, True, False, False], [True] * 5,
                          [True, False, False, False, False]]  # fmt: skip


def _tiny(vocab: int, seed: int = 0) -> Decoder:
    from cheme_slm.config import load_config

    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    torch.manual_seed(seed)
    return Decoder(type(cfg.model)(**{**cfg.model.__dict__, "vocab_size": vocab}))


def _cfg_dict(tmp_path: Path, **over) -> dict:
    raw = yaml.safe_load((ROOT / "configs" / "t2_grpo.yaml").read_text())
    raw.update(run_dir=str(tmp_path / "run"), report=str(tmp_path / "report.md"), **over)
    return raw


def _cfg(tmp_path: Path, **over):
    p = tmp_path / "grpo.yaml"
    p.write_text(yaml.safe_dump(_cfg_dict(tmp_path, **over)))
    return load_grpo_config(p)


def _group(new, mask, rewards) -> grpo.Group:
    return grpo.Group(_calc_prompt(), [1, 2, 3], new, mask, [""] * len(rewards), rewards,
                      ["x"] * len(rewards))  # fmt: skip


def test_step_raises_the_log_prob_of_the_rewarded_completion(tmp_path):
    cfg = _cfg(tmp_path, kl_coef=0.0, lr=1e-2, warmup_updates=0)
    model, ref = _tiny(64), _tiny(64)
    new = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]])
    mask = torch.ones_like(new, dtype=torch.bool)
    g = _group(new, mask, [1.0, 0.0])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    dev = torch.device("cpu")

    def lp():
        with torch.no_grad():
            return grpo.sequence_logprobs(model, g.ids, new, dev).sum(1)

    before = lp()
    st = grpo.grpo_step(model, ref, opt, [g], cfg, cfg.lr, dev)
    after = lp()
    assert not st["skipped"] and st["trained_tokens"] == 8
    assert after[0] > before[0] and after[1] < before[1]


def test_constant_reward_groups_do_not_update_the_model(tmp_path):
    cfg = _cfg(tmp_path)
    model, ref = _tiny(64), _tiny(64)
    w = [p.detach().clone() for p in model.parameters()]
    new = torch.tensor([[10, 11], [20, 21]])
    g = _group(new, torch.ones_like(new, dtype=torch.bool), [0.3, 0.3])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    st = grpo.grpo_step(model, ref, opt, [g], cfg, 1e-2, torch.device("cpu"))
    assert st["skipped"] and st["zero_variance_groups"] == 1
    assert all(torch.equal(a, b) for a, b in zip(w, model.parameters(), strict=True))


def test_masked_padding_with_extreme_log_probs_gives_finite_gradients(tmp_path):
    cfg = _cfg(tmp_path, kl_coef=1.0, warmup_updates=0)
    model, ref = _tiny(64, seed=0), _tiny(64, seed=1)
    with torch.no_grad():  # make the reference put ~zero mass on token 63 (the padding)
        ref.embed.weight[63] = 0
        ref.embed.weight[63, 0] = -1e4
    new = torch.tensor([[10, 63, 63, 63], [20, 21, 63, 63]])
    mask = torch.tensor([[True, False, False, False], [True, True, False, False]])
    g = _group(new, mask, [1.0, 0.0])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    st = grpo.grpo_step(model, ref, opt, [g], cfg, 1e-3, torch.device("cpu"))
    assert st["trained_tokens"] == 3
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert torch.isfinite(torch.tensor(st["grad_norm"])) and st["kl"] >= 0


def test_config_rejects_test_split_and_reward_orders_that_invite_gaming(tmp_path):
    with pytest.raises(ConfigError):
        _cfg(tmp_path, dev_benchmark="evaluation/cheme/test.jsonl")
    bad = {**_cfg_dict(tmp_path)["rewards"], "no_call": 0.5}  # declining beats a wrong call
    with pytest.raises(ConfigError):
        _cfg(tmp_path, rewards=bad)
    bad = {**_cfg_dict(tmp_path)["rewards"], "missing_wrong": 1.0}
    with pytest.raises(ConfigError):
        _cfg(tmp_path, rewards=bad)


def test_budget_entry_is_required(tmp_path):
    cfg = _cfg(tmp_path, budget="nope")
    b = tmp_path / "budget.yaml"
    b.write_text("runs: {}\n")
    with pytest.raises(SystemExit):
        grpo._budget(cfg, b)


# --- end to end ----------------------------------------------------------------------------------


@pytest.mark.skipif(not TOK_DIR.is_dir(), reason="needs the frozen tokenizer")
def test_end_to_end_tiny_run_resumes_keeps_base_and_exports(tmp_path):
    from cheme_slm.config import ReleaseConfig, load_config, load_release_config
    from cheme_slm.inference.bundle import export_bundle

    tok = ChemeTokenizer.load(TOK_DIR)
    raw = yaml.safe_load((ROOT / "configs" / "tiny.yaml").read_text())
    raw["model"].update(vocab_size=tok.vocab_size, max_seq_len=512, d_model=32, head_dim=8,
                        ffn_hidden=64, n_layers=1)  # fmt: skip
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(raw))
    base_cfg = load_config(tmp_path / "base.yaml")
    torch.manual_seed(0)
    base_path = ckpt.save(tmp_path / "base", {
        "model": Decoder(base_cfg.model).state_dict(), "optimizer": {},
        "consumed_valid_tokens": 0, "updates": 0, "loader_state": {}, "rng": ckpt.rng_state(),
        "config": base_cfg, "provenance": {"tokenizer_sha256": tokenizer_hash(TOK_DIR)},
    })  # fmt: skip
    base_bytes = base_path.read_bytes()

    sys_c = {"role": "system", "content": SYSTEM["calculate"]}
    conv = {"id": "c", "category": "calculation", "family": "mixer", "messages": [
        sys_c, {"role": "user", "content": Q}, {"role": "assistant", "tool_call": CALL},
        {"role": "tool", "content": dump_json(run_tool(CALL))},
        {"role": "assistant", "content": "Total 120 kg/h.\nFINAL: 120 kg/h"}]}  # fmt: skip
    miss = {"id": "m", "category": "missing_input", "family": "f", "messages": [
        sys_c, {"role": "user", "content": MISSING_Q},
        {"role": "assistant", "content": "Please give it.\nFINAL: missing_data"}]}  # fmt: skip
    data = tmp_path / "sft"
    data.mkdir()
    rows = [{**conv, "id": f"c{i}"} for i in range(3)] + [{**miss, "id": f"m{i}"} for i in range(2)]
    for split in ("train", "val"):
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    budget = tmp_path / "budget.yaml"
    budget.write_text("runs:\n  t2_grpo: {max_minutes: 5, max_tokens: 100000}\n")
    over = dict(base_checkpoint=str(base_path), tokenizer_dir=str(TOK_DIR), data_dir=str(data),
                updates=3, prompts_per_update=2, group_size=2, max_new_tokens=8,
                eval_interval_updates=1, checkpoint_interval_updates=1,
                warmup_updates=1)  # fmt: skip
    cfg_path = tmp_path / "grpo.yaml"
    cfg_path.write_text(yaml.safe_dump(_cfg_dict(tmp_path, **over)))
    args = ["--config", str(cfg_path), "--device", "cpu", "--budget", str(budget), "--no-dev"]

    assert grpo.main([*args, "--max-updates", "2"]) == 0  # stops early ...
    run_dir = tmp_path / "run"
    assert ckpt.load(ckpt.latest_path(run_dir))["updates"] == 2
    assert not (tmp_path / "report.md").exists()
    assert grpo.main(args) == 0  # ... and resumes to the end
    st = ckpt.load(ckpt.latest_path(run_dir))
    assert st["updates"] == 3 and st["provenance"]["stage"] == "grpo"
    assert len(list(run_dir.glob("step_*.pt"))) == 1
    metrics = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [m["updates"] for m in metrics] == [1, 2, 3]
    report = (tmp_path / "report.md").read_text()
    assert "Held-out prompts" in report and "Zero-variance groups" in report
    assert base_path.read_bytes() == base_bytes  # the SFT checkpoint is never written

    rc_raw = yaml.safe_load((ROOT / "configs" / "release_t2.yaml").read_text())
    rc_raw.update(checkpoint=str(ckpt.latest_path(run_dir)), tokenizer_dir=str(TOK_DIR),
                  out_dir=str(tmp_path / "bundle"))  # fmt: skip
    (tmp_path / "rel.yaml").write_text(yaml.safe_dump(rc_raw))
    rc: ReleaseConfig = load_release_config(tmp_path / "rel.yaml")
    assert (export_bundle(rc) / "model.safetensors").is_file()
