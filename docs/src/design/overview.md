# Design overview

This section describes how `Resonax.jl` works and why. Each page states which parts
exist now and which parts are planned. The
[roadmap issues](https://github.com/sam-bailey/Resonax.jl/issues?q=label%3Aroadmap)
track the work.

## Layers

`Resonax.jl` has two kinds of code. Setup code runs once for each problem. Model code
runs at each evaluation and must be differentiable.

| Layer | Directory | Role | Status |
|---|---|---|---|
| Setup | `src/spec/` | Quantum numbers, channels, angular coupling (`WignerSymbols.jl`), Coulomb functions (`Arblib.jl`), Chebyshev expansions, fold setup, reaction compilation | Done (Phase 1) |
| Forward model | `src/model/` | Brune and formal R-matrix, collision matrix, cross sections, analytic resolution fold | In progress ([Phase 2](https://github.com/sam-bailey/Resonax.jl/issues/2)) |
| Problem | `src/Problem.jl` | Flat free-parameter vector, bounds, scales, data groups, chi-squared and the fit objective | Done (Phase 3) |
| Optimizer | `src/optimize/` | Sector-factored derivatives, Saddle-Free Trust-Region Newton, active set | In progress ([Phase 3](https://github.com/sam-bailey/Resonax.jl/issues/3)) |
| Search | `src/explore/` | Asynchronous multi-island cold-start search | Planned ([Phase 4](https://github.com/sam-bailey/Resonax.jl/issues/4)) |
| Inference | `ext/ResonaxBayesExt.jl` | Multi-basin MCMC and mode weights | Planned ([Phase 5](https://github.com/sam-bailey/Resonax.jl/issues/5)) |

## Rules that hold across the package

- **Generic numbers in the model.** Code in `src/model/` and `src/optimize/` accepts
  any `T <: Number`. One implementation then runs `Float64`, nested
  `ForwardDiff.Dual` for exact second derivatives, `Double64` (`DoubleFloats.jl`)
  for badly conditioned valleys, and `Arblib.jl` balls for certified results.
- **No `Float64`-only code on the differentiated path.** The model must not call
  LAPACK `eigen`, `svdvals` or `Arblib` inside a differentiated function. Eigen
  solves run only outside AD, for example for pole seeds and observed-level output.
  A test with nested `ForwardDiff.Dual{Dual{Float64}}` guards this rule.
- **Sector sizes are runtime values, with preallocated workspaces.** Each ``J^\pi``
  sector has ``C_s`` channels and ``N_s`` levels, with ``C_s \le 9`` and
  ``N_s \le 6`` on 18F. The derivative engine keeps one workspace of dense buffers
  for each sector and uses a small in-place LU
  (`src/optimize/SmallLinalg.jl`) and BLAS products. `StaticArrays.jl` sizes were
  measured and rejected: `inv` of a static ``9 \times 9`` matrix takes about 8 µs,
  the small LU takes 2.4 µs with 14 right-hand sides, BLAS `zgemm` at ``9 \times 9``
  takes 0.46 µs, and each static size adds about 3 s of compilation.
- **Fast first use.** The sector sizes are runtime values, so one
  `PrecompileTools.@compile_workload` serves all sizes. It runs `fit` on two small
  problems (analytic fold and unfolded data, both `ForwardDiff` chunk sizes). The
  target is package load plus a first fit in about 1 s to 2 s. Measured: package
  load 1.9 s and a first fit of the 14N problem 0.49 s. The 18F problem takes 11 s
  to build and 5.5 s for a first 3-step fit.
- **Small core dependencies.** Heavy optional features (MCMC, plots) live in package
  extensions under `ext/`. They load only when the user loads their trigger
  packages.

## Pages

- [Forward model](forward-model.md): the rational Brune solve, formal-parameter
  derivatives and the smoothness penalty.
- [Optimizer](optimizer.md): sector-factored derivatives and the trust-region
  solver.
- [Search and inference](explore-and-inference.md): the asynchronous `explore` pool
  and multi-basin MCMC.
- [Why Julia](why-julia.md): the reasons for a native Julia package.
