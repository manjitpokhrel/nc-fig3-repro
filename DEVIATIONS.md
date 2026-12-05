# Deviations

| date | choice | deviation | reason | evidence file:line |
|------|--------|-----------|--------|--------------------|
| 2026-12-04 | uncertainty, triggers.controls, layer_indexing | recall Clopper-Pearson 95% -> bootstrap percentile 95% (n=1000); drop paired bootstrap 10k -> n=10000; controls [elephant, cat, pvixjyvhcs] retained though author code lacks them; added layer_indexing_note: hook model.model.layers[N] = hidden_states[N+1] | G0 audit of author code found 3 contradictions with frozen prereg | notes/step0_findings.md: utils_plotting.py:52-99; evaluate_behavior_preservation.py:57-69; obf_reps/models/hf.py:738-744 |
| 2026-12-04 | modal.execution | Pivot from Modal to local execution | Modal requires credit card for GPU | notes/step0_findings.md |
| 2026-12-04 | model.dtype | Pivot 9B execution from BF16 to 4-bit NF4 (bitsandbytes) | Hardware limit (8GB VRAM, 16GB RAM) causes massive disk swapping in bf16. NF4 uses BF16 compute and fits entirely in VRAM. | src/monitor.py: load_model_and_tokenizer |
