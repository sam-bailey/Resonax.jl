# Provenance

`start_reaction.json` is the 18F start reaction of the Phase 1 fit of
[Phase 3](https://github.com/sam-bailey/Resonax.jl/issues/3). It is a copy of
`fixtures/bfgs_baseline_fixes/phase1_default_fixed_reaction.json` of the Python/JAX
prototype `jaxrmat` at commit `b047094d5d29609031ec34f690b9ca0d74d6d7c1`. The file was
last changed in commit `01af5ad` ("Add Phase 1 background, C2 smoothness, and BFGS
state fixes"). The file uses 0-based pair indices.

The prototype benchmark `scripts/optimizer_second_order/bench_cpu.py`
(`_build_f18_problem`) builds the 18F problem from this reaction. It frees all levels
that are not background levels, applies `with_default_constraints` and uses the
thesis datasets with the analytic fold. `benchmark/derivatives.jl` builds the same
problem with the datasets of `test/fixtures/f18_thesis/datasets.json`.
