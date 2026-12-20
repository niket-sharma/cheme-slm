import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "colab_sync", Path(__file__).resolve().parents[1] / "scripts" / "colab_sync.py"
)
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)


def _ckpt(d: Path, n: int, latest: bool = True) -> str:
    name = f"step_{n:08d}.pt"
    (d / name).write_bytes(f"ckpt{n}".encode())
    if latest:
        (d / "latest").write_text(name)
    return name


def test_mirror_keeps_one_checkpoint_on_drive_and_prunes_local(tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    local.mkdir()
    (local / "metrics.jsonl").write_text("{}\n")
    _ckpt(local, 10)
    assert cs.sync_once(local, drive) == "step_00000010.pt"
    for n in (20, 30, 40):
        _ckpt(local, n)
        cs.sync_once(local, drive, keep_local=2)
    assert sorted(p.name for p in drive.glob("step_*.pt")) == ["step_00000040.pt"]
    assert (drive / "latest").read_text() == "step_00000040.pt"
    assert (drive / "step_00000040.pt").read_bytes() == b"ckpt40"
    assert (drive / "metrics.jsonl").read_text() == "{}\n"
    assert sorted(p.name for p in local.glob("step_*.pt")) == [
        "step_00000030.pt",
        "step_00000040.pt",
    ]
    assert not list(drive.glob("*.part"))


def test_no_checkpoint_yet(tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    local.mkdir()
    assert cs.sync_once(local, drive) is None


def test_restore_roundtrip(tmp_path):
    local, drive, fresh = tmp_path / "local", tmp_path / "drive", tmp_path / "fresh"
    local.mkdir()
    (local / "train.log").write_text("log\n")
    _ckpt(local, 7)
    cs.sync_once(local, drive)
    assert cs.restore(drive, fresh) == "step_00000007.pt"
    assert (fresh / "latest").read_text() == "step_00000007.pt"
    assert (fresh / "step_00000007.pt").read_bytes() == b"ckpt7"
    assert (fresh / "train.log").read_text() == "log\n"
    assert cs.restore(tmp_path / "empty", fresh) is None
