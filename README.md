# ChemE-SLM

A chemical-engineering small language model (50M, then 151M parameters) pretrained from scratch
on a single laptop GPU, with a local assistant that answers directly, from retrieved references,
or through verified calculation tools.

No results are claimed yet. See `plan/fast-plan-cheme-slm.md` for the plan and `TASKS.md` for status.

```
make sync    # install (CUDA 12.8 wheels)
make check   # lint + tests
make env     # probe the GPU
```
