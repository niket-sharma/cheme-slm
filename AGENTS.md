# Agent rules for `cheme-slm`

The execution plan is `plan/fast-plan-cheme-slm.md`. Rationale is in `plan/spec-cheme-slm.md`;
the full backlog is `plan/plan-cheme-slm.md`. Task status is in `TASKS.md`.

1. **One task card per session.** Read the plan, `TASKS.md` and the cited spec sections first.
   The `plan/` directory is local only and gitignored; read it, never commit it.
2. **Tests before implementation** for model, loss, data and checkpoint code.
3. **Tunable values live in `configs/`**, never in `.py` defaults. Interfaces shared between the
   model track (F2) and the data track (F3) live in `src/cheme_slm/contracts.py`.
4. **Never loosen a tolerance to make a test pass.** Never fabricate results, permissions or
   reviewed data.
5. **Stay inside the task's files.** If acceptance needs a change elsewhere, stop and report.
6. **No run beyond the smoke budget** (`configs/budget.yaml` → `smoke`) without a limit recorded
   under `runs:` in that file.
7. **Never push, publish or upload.**
8. **End every task with:** files changed, tests added, commands run, results, known limitations,
   next unblocked task.

A task is done only when its **Done** command from the plan exits zero.

## Environment

- Python 3.12, `uv`, Ruff, pytest. `make sync` installs CUDA 12.8 wheels (laptop);
  `make sync-cpu` installs CPU wheels (CI). Never install both extras.
- SDPA only; no `flash-attn` package. No high-level trainers (HF Trainer, Lightning).
- Keep active data on the Linux filesystem, not `/mnt/c/`.
- No proprietary or employer data, anywhere.
