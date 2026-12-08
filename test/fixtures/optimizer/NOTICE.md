# Provenance

These fixtures hold the three small Gate 3 fit problems of
[Phase 3](https://github.com/sam-bailey/Resonax.jl/issues/3): `c12_obs` (observed
12C(p,p) with a smooth `R0` background), `a4_4lvl` (the synthetic bank case `A4`
with a perturbed start) and `n14_obs` (synthetic observed p+14N with noise).

`tools/jaxrmat/dump_optimizer_cases.py` wrote them from the Python/JAX prototype
`jaxrmat` at commit `b047094d5d29609031ec34f690b9ca0d74d6d7c1`. The script uses the
case builders `_build_12c_problem`, `_build_a4_problem` and `_build_14n_problem` of
`scripts/optimizer_second_order/bench_cpu.py`. Run it from the `jaxrmat` root:

```bash
uv run --frozen python /path/to/Resonax.jl/tools/jaxrmat/dump_optimizer_cases.py /path/to/output
```

Each case directory holds:

- `start_reaction.json`: the start reaction after `with_background` and
  `with_default_constraints` (0-based pair indices).
- `dataset_<i>.json`: the datasets (0-based exit pairs). The 14N data has the
  prototype's seeded noise, so it is copied, not regenerated.
- `problem.json`: the prototype's free-parameter names, `x0`, bounds and scales;
  chi-squared, `brune_log_det`, the smoothness penalty and the predictions at `x0`;
  and the end point of a prototype BFGS fit with `chi2_tol = 0.01` (`fit.x`,
  `fit.chi2`).

The Gate 3 reference minima (`3002.72`, `295.45`, `167.21`) are from the prototype
benchmark `fixtures/optimizer_second_order/cpu.json` (`fast` cases). The BFGS end
points in `problem.json` are near these minima, but not at them: the 12C end point
has chi-squared `3003.27`.
