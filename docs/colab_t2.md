# T2 (ChemE-SLM-151M) pretraining on Google Colab (F8-01)

The laptop needs ~75 h for T2, and its first attempt stalled and died at update 110. This guide runs
**the same run** on a Colab Pro A100 or H100 instead. It uses the same model, tokenizer, shards, LR
schedule, 3.5B tokens and 262,144 tokens per update. Only the micro-batch size changes. Expected
time is about 10–15 h on an A100 and less on an H100. The notebook measures the real speed first.

Files:

| File | Purpose |
|---|---|
| `notebooks/t2_colab.ipynb` | The Colab notebook (Run all) |
| `configs/t2_151m_colab.yaml` | T2 config with the Colab micro-batch size and budget key `t2_colab` |
| `configs/budget.yaml` → `t2_colab` | Recorded limit: 3.5B tokens, 1200 min per process, $0 extra (Pro compute units) |
| `scripts/pack_for_colab.sh` | Packs code and shards for upload |
| `scripts/colab_sync.py` | Mirrors the run to Drive, keeping one checkpoint, and restores it in a new session |

## 1. Pack on the laptop (~2 min)

```bash
cd ~/ai/cheme-slm
git status                     # must be clean: the run records the commit
scripts/pack_for_colab.sh /mnt/c/Users/<you>/Downloads/cheme-slm-colab
```

This writes `cheme-slm-code.tar.gz` (a few MB: git-tracked files, `.git`, the tokenizer and
`runs/t1/gate_model.json`), `cheme-slm-shards.tar` (~4.9 GB) and `SHA256SUMS`. `plan/` is not
included. Writing to `/mnt/c/...` makes the folder visible to Windows for the upload.

## 2. Upload to Google Drive (once; ~5 GB)

1. Open drive.google.com → **My Drive** → **New → Folder upload** → pick `cheme-slm-colab`.
   The result must be `My Drive/cheme-slm-colab/cheme-slm-code.tar.gz` and `.../cheme-slm-shards.tar`.
   Google Drive for desktop works too.
2. Space: about 5 GB for the upload, plus ~1.8 GB for the one checkpoint the sync keeps. That fits
   in the free 15 GB.

## 3. Open the notebook in Colab

1. colab.research.google.com → **File → Upload notebook** → `notebooks/t2_colab.ipynb`.
   You can also upload it to the Drive folder and open it from there.
2. **Runtime → Change runtime type → A100 GPU** (or H100). Turn on **High-RAM** if offered.
   Do not use T4: it is slower than the laptop and the notebook refuses it.
3. Check your units at the top right (**⋮ → View resources**, or the RAM/Disk badge). Pro gives
   100 compute units a month. An A100 uses roughly 10–15 units an hour (the live rate is shown
   there), so a 10–15 h run can use most or all of a month's units. If units run out mid-run,
   the checkpoint on Drive is kept. Continue when units refill, or on an L4.

## 4. Run all

**Runtime → Run all**, then allow the Drive access prompt. The cells:

| # | Cell | Time |
|---|---|---|
| 1 | Mount Drive, check the uploads | <1 min |
| 2 | GPU check (rejects T4/P100/V100) | — |
| 3 | Unpack code and shards to the local disk | 2–5 min |
| 4 | `uv sync --extra cu128` from `uv.lock` | 2–4 min |
| 5 | Restore the checkpoint and tuned config from Drive (no-op the first time) | 0–2 min |
| 6 | **Benchmark** (first session only): searches micro-batch sizes, saves the choice to Drive as `tuned_batch.json` along with `reports/t2_colab_perf.md`, and prints tokens/s and predicted hours. Later sessions apply the saved choice to the config | 10 min |
| 7 | Start `train_until_done.sh` and the Drive sync in the background | — |
| 8 | **Monitor**: progress, CE, tok/s and ETA every 5 min, until the run finishes | the run |
| 9 | Final sync and the `scale` gate (T2 must beat T1's held-out CE on every bucket); report to Drive | ~5 min |

Check cell 6's output before you leave. If the predicted time is far above ~15 h on an A100, the
GPU is not the one you expected. Stop and tell me.

**The micro-batch size is always a divisor of 128** (1, 2, 4, 8 or 16), so every update is exactly
128 rows: the same rows, in the same order, as the laptop config. The tuned config is saved to
Drive (`tuned_batch.json`) and reused on every later session, so the setting never changes mid-run.

## 5. Keeping it alive, and disconnects

- Colab Pro needs **the browser tab to stay open**. Background execution after you close the tab
  is a Pro+ feature. Keep the laptop awake and online with the tab open. Training runs on Google's
  GPU, so the laptop stays cool.
- Sessions can still drop: idle timeouts, the 24 h session cap, or units running out. The trainer
  checkpoints every 30 min, and the sync copies the newest checkpoint to Drive within 5 min. To
  recover, **reconnect and Run all**. Unpack and `uv sync` run again (a new VM has an empty disk),
  the benchmark is skipped, the checkpoint is restored, and training resumes. At most ~35 min of
  work is redone. Resume is exact, because the loader's position and RNG are in the checkpoint.
- Stopping the monitor cell does not stop training. The **Stop** cell at the bottom does.

## 6. Bring the result back (after cell 9)

From Drive, download the folders `cheme-slm-colab/runs/` and `cheme-slm-colab/reports/` (Drive zips
them; unzip into one folder, so that it contains `runs/t2/` and `reports/`). Then:

```bash
cd ~/ai/cheme-slm
uv run python -m cheme_slm.tools.import_run --src /mnt/c/Users/<you>/Downloads/cheme-slm-colab-out
scripts/f8_02.sh        # SFT, bundle, fresh-process verify, comparison report
```

`import_run` copies nothing unless the run is finished, matches the T2 config and the frozen
tokenizer, has finite weights and a recorded commit, and passed the `scale` gate. The stalled
laptop attempt in `runs/t2` is renamed to `runs/t2_replaced`, not deleted. Record the batch values
from `tuned_batch.json` in `configs/t2_151m_colab.yaml`.

The `scale` gate's reload check compares logits on the same GPU type that recorded them.
`reports/t2.md` from cell 9 is the gate result. Re-running it on the laptop GPU can differ by
kernel numerics, so treat that only as a sanity check. Next comes F8-02 (T2 SFT, bundle and
re-evaluation) on the laptop.

## 7. Updating the code mid-run (speed settings, 2026-12-21)

The first Colab session ran at about 31.9k tok/s on an A100, an ETA of ~30 h. Two causes: the
loss's FP32 vocab projection ran without TF32, and the blocks ran eager. `configs/t2_151m_colab.yaml`
now sets `run.fp32_matmul_precision: high` (TF32 inside training updates only; evaluation and the
logit fingerprint stay at full FP32) and `run.compile: true` (compiled blocks for training; the
state_dict is unchanged). The per-micro-batch GPU syncs are also gone. On the laptop, these changes
raised throughput from 12.8k to 19.0k tok/s with the same first-update loss. The gain on an A100
should be larger.

To switch a running session to new code:

1. Laptop: commit, then `CODE_ONLY=1 scripts/pack_for_colab.sh /mnt/c/Users/<you>/Downloads/cheme-slm-colab`.
2. Drive: replace `cheme-slm-colab/cheme-slm-code.tar.gz` with the new file.
3. Colab: run the **Stop** cell (the last cell). It waits for the next checkpoint, up to 30 min,
   stops training and syncs to Drive.
4. **Run all.** Cell 3 unpacks the new code, the checkpoint resumes, and the monitor shows the new
   tok/s after about 20 updates.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `upload cheme-slm-code.tar.gz to ...` | The folder must be `My Drive/cheme-slm-colab`, or edit `DRIVE_DIR` in cell 1 |
| `sha256 mismatch` from the loader | The shards upload is corrupted. Compare `sha256sum` of the tar on both sides (`SHA256SUMS`) and upload again |
| CUDA out of memory | Edit `tuned_batch.json` on Drive to a smaller `micro_batch_size` (a divisor of 128), then Run all |
| `dubious ownership` from git | Fixed in cell 3 (`--no-same-owner`, `safe.directory`); without it the run's provenance has no git commit and the scale gate fails |
| Crash right after resume mentioning `inductor`/`compile` | Set `compile: false` in `configs/t2_151m_colab.yaml`, repack with `CODE_ONLY=1`, upload, Run all (TF32 alone still helps) |
| `training loop has exited` early | Read the last lines of `runs/t2/train.log`. After 3 consecutive crashes the loop stops on purpose |
| `uv sync` fails on Python version | Run `uv python install 3.12` in a cell, then cell 4 again |
