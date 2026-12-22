"""Upload a release bundle to a Hugging Face model repo (private unless ``--public``).

    uv run --with huggingface_hub python scripts/hf_upload.py --repo <user>/ChemE-SLM-151M-SFT
    uv run --with huggingface_hub python scripts/hf_upload.py --repo <user>/ChemE-SLM-151M-SFT --yes

Without ``--yes`` it only lists what would be uploaded. By default the repo is created private
and the script refuses to upload into an existing public repo. ``--public`` creates the repo
public (or makes an existing one public) after the upload; the owner decided that on 2026-12-22,
after the data-license sign-off. Needs ``hf auth login`` first.

Uploaded: the bundle's files (weights, config, tokenizer, chat template, generation defaults,
provenance, reference logits), the model card as README.md, and the evaluation figures under
figures/. The staged folder is a complete bundle of its own: ``checksums.sha256`` is rewritten to
cover the card and figures, and the full fresh-process check (files plus reference logits) runs
on it before anything is uploaded, so a downloaded copy passes ``inference.bundle --verify``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(bundle: Path, card: Path, figures: Path, out: Path) -> list[Path]:
    from cheme_slm.inference.bundle import CHECKSUMS_FILE, write_checksums

    for p in bundle.rglob("*"):
        if p.is_file() and p.name not in ("README.md", CHECKSUMS_FILE):
            dst = out / p.relative_to(bundle)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    shutil.copy2(card, out / "README.md")
    (out / "figures").mkdir()
    for p in sorted(figures.glob("*.png")):
        shutil.copy2(p, out / "figures" / p.name)
    write_checksums(out)
    return sorted(p for p in out.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", required=True, help="<user or org>/<name>")
    ap.add_argument("--bundle", default="artifacts/releases/t2")
    ap.add_argument("--card", default="MODEL_CARD_T2.md")
    ap.add_argument("--figures", default="reports/figures")
    ap.add_argument("--yes", action="store_true", help="upload (default: list only)")
    ap.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    a = ap.parse_args(argv)
    bundle, card, figures = (ROOT / a.bundle, ROOT / a.card, ROOT / a.figures)
    for p in (bundle / "model.safetensors", bundle / "provenance.json", card):
        if not p.is_file():
            raise SystemExit(f"missing {p}")
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(bundle, card, figures, Path(tmp))
        total = sum(f.stat().st_size for f in files)
        for f in files:
            print(f"  {f.relative_to(tmp)}  ({f.stat().st_size / 1e6:.1f} MB)")
        vis = "public" if a.public else "private"
        print(f"{len(files)} files, {total / 1e6:.0f} MB -> {a.repo} ({vis})")
        from cheme_slm.inference.bundle import verify_bundle

        report = verify_bundle(tmp)
        if not report["ok"]:
            raise SystemExit(f"staged bundle fails verification: {report}")
        print("staged bundle verified (checksums and reference logits)")
        if not a.yes:
            print("dry run: nothing uploaded (add --yes to upload)")
            return 0
        from huggingface_hub import HfApi

        api = HfApi()
        url = api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
        if not a.public and not api.model_info(a.repo).private:
            raise SystemExit(f"{a.repo} exists and is public; refusing (pass --public)")
        msg = "ChemE-SLM-151M-SFT bundle, model card and figures"
        api.upload_folder(repo_id=a.repo, folder_path=tmp, repo_type="model", commit_message=msg)
        if a.public:
            api.update_repo_settings(a.repo, private=False, repo_type="model")
        private = api.model_info(a.repo).private
        if private == a.public:
            raise SystemExit(f"uploaded, but {a.repo} visibility is private={private}")
        print(f"uploaded to {url} ({'private' if private else 'public'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
