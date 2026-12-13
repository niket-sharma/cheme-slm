"""F3-02: exact dedup, grouped train/val split and benchmark decontamination."""

import io
import json
import random
import shutil
from pathlib import Path

import pytest
import yaml
import zstandard as zstd

from cheme_slm.data import split as split_mod
from cheme_slm.data.decontaminate import Decontaminator, benchmark_patterns
from cheme_slm.data.dedup import Deduper, dedup_key, normalize_for_dedup
from cheme_slm.data.split import SplitConfig, assign_split, group_key, run

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "evaluation" / "cheme"


# --- dedup ---------------------------------------------------------------------------------------


def test_normalization_ignores_case_and_whitespace_only():
    a = "The  Reactor\n\nis HOT."
    assert normalize_for_dedup(a) == normalize_for_dedup("the reactor is hot.")
    assert normalize_for_dedup(a) != normalize_for_dedup("the reactor is hot!")
    assert dedup_key(a) == dedup_key(" the REACTOR is\thot. ")


def test_deduper_keeps_first_occurrence():
    d = Deduper()
    assert d.add("Alpha beta", "x") is None
    assert d.add("alpha   BETA", "y") == "x"  # duplicate of x
    assert d.add("alpha gamma", "z") is None
    assert len(d) == 2


# --- decontamination -----------------------------------------------------------------------------


def test_benchmark_patterns_from_suite():
    pats = benchmark_patterns(SUITE, min_chars=40)
    assert len(pats) >= 25
    assert all(len(p) >= 40 for p in pats)
    assert all(p == normalize_for_dedup(p) for p in pats)


def test_decontaminator_catches_normalized_matches_only():
    q = "A pressure gauge on a vessel reads 250 kPa. Local atmospheric pressure is 101.325 kPa."
    dec = Decontaminator([normalize_for_dedup(q)])
    assert dec.match("Intro text. " + q.upper().replace(" ", "  ") + " More text.")
    assert dec.match("prefix\n" + q.replace(". ", ".\n"))
    assert not dec.match("A pressure gauge on a vessel reads 250 kPa.")  # partial
    assert not dec.match(q.replace("250", "260"))


def test_short_answers_are_not_patterns(tmp_path):
    shutil.copytree(SUITE, tmp_path / "s")
    pats = benchmark_patterns(tmp_path / "s", min_chars=40)
    assert not any(p in ("40 kg/h", "65 k") for p in pats)


def test_planted_duplicate_is_equivalent_for_non_ascii():
    for text in ("Straße und ﬁne Öl", "İstanbul K 25 °C", "plain ascii text"):
        v = split_mod.planted_duplicate(text)
        assert v != text and normalize_for_dedup(v) == normalize_for_dedup(text)


# --- groups and split assignment -----------------------------------------------------------------


def test_group_keys():
    rules = {"default": "doc", "open_web_math": "url_domain", "code_*": "path_prefix"}
    rec = {"id": "open_web_math/https://blog.example.org/2010/11/post/", "source": "open_web_math"}
    assert group_key(rec, rules) == "open_web_math/blog.example.org"
    rec = {"id": "code_rdkit/rdkit/Chem/Draw/__init__.py", "source": "code_rdkit"}
    assert group_key(rec, rules) == "code_rdkit/rdkit"
    rec = {"id": "code_ht/setup.py", "source": "code_ht"}
    assert group_key(rec, rules) == "code_ht/setup.py"
    rec = {"id": "pes2o_v2/123", "source": "pes2o_v2"}
    assert group_key(rec, rules) == "pes2o_v2/123"


def test_unknown_group_rule_rejected():
    with pytest.raises(ValueError, match="group rule"):
        group_key({"id": "a/b", "source": "a"}, {"default": "bogus"})


def test_assign_split_is_deterministic_and_respects_fraction():
    keys = [f"g{i}" for i in range(20000)]
    first = [assign_split(k, 0.1, "salt") for k in keys]
    assert first == [assign_split(k, 0.1, "salt") for k in keys]
    frac = sum(s == "val" for s in first) / len(keys)
    assert 0.09 < frac < 0.11
    assert all(assign_split(k, 0.0, "salt") == "train" for k in keys[:100])
    other = [assign_split(k, 0.1, "other-salt") for k in keys]
    assert other != first


# --- end to end ----------------------------------------------------------------------------------


def _write_snapshot(path: Path, records: list[dict], done: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zstd.ZstdCompressor().stream_writer(buf, closefd=False) as w:
        for r in records:
            w.write((json.dumps(r) + "\n").encode())
    path.write_bytes(buf.getvalue())
    if done:
        path.with_name(path.name + ".done").write_text("{}")


def _rec(source, bucket, rid, text):
    return {"id": f"{source}/{rid}", "source": source, "bucket": bucket, "text": text, "meta": {}}


def _words(rng, n):
    vocab = "reactor flow heat mass balance pressure column tray vapor liquid feed".split()
    return " ".join(rng.choice(vocab) + str(rng.randrange(10000)) for _ in range(n))


QUESTION = (
    "A pressure gauge on a vessel reads 250 kPa. Local atmospheric pressure is 101.325 kPa. "
    "What is the absolute pressure in the vessel, in kPa?"
)


@pytest.fixture
def mini(tmp_path):
    rng = random.Random(0)
    raw = tmp_path / "raw"
    web = [_rec("webby", "web", f"d{i}", _words(rng, 60)) for i in range(400)]
    web.append(_rec("webby", "web", "dup1", web[3]["text"].upper()))  # in-source duplicate
    web.append(_rec("webby", "web", "contam", "Homework help. " + QUESTION + " Thanks!"))
    _write_snapshot(raw / "webby" / "000.jsonl.zst", web)
    _write_snapshot(raw / "webby" / "001.jsonl.zst", [_rec("webby", "web", "x", "partial")],
                    done=False)  # fmt: skip
    sci = [_rec("sciy", "science", f"p{i}", _words(rng, 80)) for i in range(300)]
    sci.append(_rec("sciy", "science", "xdup", web[10]["text"]))  # cross-source duplicate
    _write_snapshot(raw / "sciy" / "a.jsonl.zst", sci)
    math = [
        _rec("mathy", "math", f"https://site{i % 50}.org/p{i}", _words(rng, 50)) for i in range(200)
    ]
    _write_snapshot(raw / "mathy" / "m.jsonl.zst", math)

    cfg = yaml.safe_load((ROOT / "configs" / "sources.yaml").read_text())
    cfg["raw_dir"] = str(raw)
    cfg["sources"] = [
        dict(cfg["sources"][0], id="webby", bucket="web"),
        dict(cfg["sources"][1], id="sciy", bucket="science"),
        dict(cfg["sources"][4], id="mathy", bucket="math"),
    ]
    cfg["split"]["out_dir"] = str(tmp_path / "split")
    cfg["split"]["val_tokens_per_bucket"] = 3000  # ~12 kB of text per bucket at 4 B/token
    cfg["split"]["group_by"] = {"default": "doc", "mathy": "url_domain"}
    cfg["split"]["decontaminate"]["suite"] = str(SUITE)
    cfg["split"]["audit"].update(planted_duplicates=10, planted_contaminated=5, planted_clean=5)
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path, tmp_path


def _read(path: Path) -> list[dict]:
    with open(path, "rb") as fh, zstd.ZstdDecompressor().stream_reader(fh) as z:
        return [json.loads(line) for line in io.TextIOWrapper(z, encoding="utf-8")]


def test_end_to_end(mini):
    cfg_path, tmp = mini
    report = run(cfg_path, audit_path=tmp / "audit.json")
    assert report["ok"], report["failures"]
    s = report["sources"]
    assert s["webby"]["duplicates"] == 1 and s["webby"]["contaminated"] == 1
    assert s["sciy"]["duplicates"] == 1
    assert s["webby"]["skipped_incomplete"] == ["001.jsonl.zst"]
    assert report["leakage"] == {"groups_in_both": 0, "docs_in_both": 0}
    planted = report["planted"]
    assert planted["duplicates"]["caught"] == planted["duplicates"]["planted"] == 10
    assert planted["contaminated"]["caught"] == 5
    assert planted["clean"]["kept"] == 5

    out = tmp / "split"
    texts, ids = [], []
    for sid in ("webby", "sciy", "mathy"):
        tr, va = _read(out / sid / "train.jsonl.zst"), _read(out / sid / "val.jsonl.zst")
        assert va, f"{sid} has no validation documents"
        texts += [r["text"] for r in tr + va]
        ids += [r["id"] for r in tr + va]
    assert not any(QUESTION.lower() in t.lower() for t in texts)
    assert len({normalize_for_dedup(t) for t in texts}) == len(texts)
    assert not any("planted" in i for i in ids), "planted audit records must never be written"
    # url_domain grouping: every site lands wholly in one split
    site_split = {}
    for name in ("train", "val"):
        for r in _read(out / "mathy" / f"{name}.jsonl.zst"):
            site = r["id"].split("/")[3]
            assert site_split.setdefault(site, name) == name
    assert json.loads((tmp / "audit.json").read_text())["ok"]


def test_val_size_tracks_target(mini):
    cfg_path, tmp = mini
    report = run(cfg_path, audit_path=tmp / "audit.json")
    for b in ("web", "science"):
        val_tokens = report["buckets"][b]["val_tokens_est"]
        assert 1000 < val_tokens < 6000, (b, val_tokens)  # target 3000, grouped sampling


def test_rerun_is_deterministic(mini):
    cfg_path, tmp = mini
    run(cfg_path, audit_path=tmp / "a1.json")
    first = (tmp / "split" / "webby" / "val.jsonl.zst").read_bytes()
    run(cfg_path, audit_path=tmp / "a2.json")
    assert (tmp / "split" / "webby" / "val.jsonl.zst").read_bytes() == first


def test_audit_fails_when_dedup_is_broken(mini, monkeypatch):
    cfg_path, tmp = mini
    monkeypatch.setattr(split_mod.Deduper, "add_normalized", lambda self, norm, ident: None)
    report = run(cfg_path, audit_path=tmp / "audit.json")
    assert not report["ok"]
    assert any("duplicates" in f for f in report["failures"])
    rc = split_mod.main(
        ["--config", str(cfg_path), "--audit", str(tmp / "a.json"), "--fail-on-leakage"]
    )
    assert rc == 1


def test_audit_fails_when_decontamination_is_broken(mini, monkeypatch):
    cfg_path, tmp = mini
    monkeypatch.setattr(split_mod.Decontaminator, "match_normalized", lambda self, n: False)
    report = run(cfg_path, audit_path=tmp / "audit.json")
    assert any("contaminated" in f for f in report["failures"])


def test_split_config_parse(mini):
    cfg_path, _ = mini
    sc = SplitConfig.load(cfg_path)
    assert sc.val_tokens_per_bucket == 3000
    raw = yaml.safe_load(cfg_path.read_text())
    del raw["split"]["salt"]
    cfg_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="salt"):
        SplitConfig.load(cfg_path)
