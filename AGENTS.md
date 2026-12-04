# Agent rules for nc-fig3-repro

These rules implement configs/prereg.yaml. The prereg is frozen: never change a prereg choice.
If you are forced to deviate, stop, log a dated entry in DEVIATIONS.md with reason and
file:line evidence, made BEFORE the affected run.

## Rules

1. Never change a prereg choice; if forced, stop, log in DEVIATIONS.md with file:line evidence.
2. No Modal unless your prompt says exactly "MODAL CALL APPROVED"; print a cost estimate first;
   refuse if over the $20 modal cap.
3. Never call Modal Model APIs.
4. Save raw per-example outputs every run; derive summaries from raw; never overwrite results/
   (use results/<run_id>/).
5. Write env.json per run: git SHA, python/torch/transformers/CUDA versions, GPU, HF commit hash
   of every model+dataset.
6. Cite file:line for claims about reference code, else say "not verified".
7. Report negative/inconclusive results plainly; never round favorably.
8. Native Windows 11 PowerShell; repos at F:\neurips-hackathon\repos; pathlib, UTF-8,
   no bash-only scripts; code must run on Linux too.
9. Unsure => stop and ask.
