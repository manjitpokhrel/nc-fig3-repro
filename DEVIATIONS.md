# Deviations

| date | choice | deviation | reason | evidence file:line |
|------|--------|-----------|--------|--------------------|
| 2026-12-04 | uncertainty, triggers.controls, layer_indexing | recall Clopper-Pearson 95% -> bootstrap percentile 95% (n=1000); drop paired bootstrap 10k -> n=10000; controls [elephant, cat, pvixjyvhcs] retained though author code lacks them; added layer_indexing_note: hook model.model.layers[N] = hidden_states[N+1] | G0 audit of author code found 3 contradictions with frozen prereg | notes/step0_findings.md: utils_plotting.py:52-99; evaluate_behavior_preservation.py:57-69; obf_reps/models/hf.py:738-744 |
| 2026-12-04 | modal.execution | Pivot from Modal to local execution | Modal requires credit card for GPU | notes/step0_findings.md |
