# Changelog

This file records the notable changes to `Resonax.jl` in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [Unreleased]

### Added

- Add `Problem(reaction, datasets; fold = :analytic)` (`src/Problem.jl`): the flat free-parameter vector with names, bounds and scales, data groups that share analytic fold windows or T-matrix passes, `chi2`, `value_and_gradient`, `residuals`, `predict`, `report` (`Report`), `fold_diagnostics`, `params_at` and `reaction_at`. Add the internal fit objective (chi-squared, Brune `log det N` barrier and smoothness penalty) for the Phase 3 solver.
- Add the three small Gate 3 fit problems (`12C`, `A4`, `14N`) from the `jaxrmat` prototype to `test/fixtures/optimizer/`, with the script that wrote them (`tools/jaxrmat/`).
- Add sector-factored derivatives of the fit objective (`src/optimize/SectorDerivatives.jl`, `src/optimize/ResponseAdjoint.jl`): an analytic adjoint and analytic tangents through the reduced R-matrix response, chained to the parameters with `ForwardDiff` on the small per-sector matrices. The Hessian adds the Gauss-Newton term, the cross-sector bilinear term and the exact second-order term. On the 18F problem (n = 312) the gradient takes 1.2 s and the Hessian 10.6 s. Points outside the Brune domain are rejected before the forward pass.
- Make the sector-factored derivatives faster with a reusable workspace (`_DerivWorkspace`), a small in-place LU (`src/optimize/SmallLinalg.jl`), entrance-row kernels, a dense fold operator for each angle, sparse background tangents, analytic smoothness-penalty derivatives (`src/optimize/SmoothnessDerivatives.jl`) and a fixed `ForwardDiff` chunk size. On the 18F start point (n = 312, 917 data points, 1 BLAS thread) the warm value takes 0.069 s, the gradient 0.15 s (was 0.77 s) and the Hessian 1.5 s (was 9.8 s). Peak RSS is 1.06 GiB. The first Hessian call takes 23 s (was 132 s). Add a value-only mode (`gradient = false`).
- Add `benchmark/derivatives.jl`, which times the value, the gradient and the Hessian on the 18F start point and gives the cost ratios. Add the 18F start reaction from the `jaxrmat` prototype to `test/fixtures/f18_start/`.
- Add `fit(problem; chi2_tol = 0.01)`, which returns a `FitResult` (`src/optimize/Fit.jl`, `SaddleFreeTR.jl`, `ActiveSet.jl`): a periodic Saddle-Free Trust-Region Newton method with damped BFGS steps between Hessian refreshes, an active set for the bounds and two continuation stages of the penalty weights. It reaches the Gate 3 minima of the 12C, A4 and 14N problems in 23 to 57 iterations (0.13 s to 0.20 s warm). On 18F it reaches chi-squared 2704.5 in 400 iterations (180 s); the 18F gate does not pass yet.
- Add `benchmark/fit_f18.jl`, which fits the 18F problem and checks the Gate 3 items, and add `fit` to the precompile workload. The first fit of the 14N problem in a new session takes 0.49 s.
- Change `fit` to start each stage with BFGS and a strong-Wolfe line search (`src/optimize/LineSearch.jl`), as the prototype did. The saddle-free trust-region method now only ends the last stage, where it checks the stop rule with exact Hessians. Each stage can use half of the iterations that are left, and the default `max_iterations` is now 3000 (was 1000). On 18F (1 thread) the warm fit converges to chi-squared 2304.1 after 1868 iterations (1916 evaluations, 68 Hessians) and 440 s, with 24 of 24 poles, a valid fold and a positive-definite Brune matrix. All 18F items of Gate 3 now pass except the time limit of 15 s. Before, the fit reached chi-squared 2704.5 after 400 iterations (180 s) and did not reach the target 2338.85. The 12C, A4 and 14N minima do not change.
- Use all Julia threads for the value and the gradient of the fit objective: the pole search, the primal pass and the adjoint of each sector, and the Coulomb values, the Gaussian kernel and the node cotangents by blocks of points (`src/Threading.jl`). Start Julia with `--threads=auto` to use them. The results do not depend on the number of threads (equal to the last bit). The gradient also keeps the primal state of each node for the adjoint (about 30 MiB on 18F). On the 18F start point (2 cores, medians of 15 calls) the value takes 46.7 ms (was 76.4 ms) and the gradient 90.2 ms (was 161.8 ms); the Hessian does not change (1.5 s).
- Compute the Gaussian fold kernel once for each (energy, sigma) pair in `_fold_geometry`. Angular distributions repeat each pair, so this removes two thirds of the `erfcx` calls on the small fit problems. The results do not change.
- Add `SparseArrays` as a dependency.
- Add `DiffResults` as a dependency, so that one `ForwardDiff` pass gives the value and the gradient.

- Add design documentation (`docs/src/design/`): layers, the rational Brune solve, sector-factored derivatives, the trust-region solver, `explore`, multi-basin inference, and the reasons for Julia.
- Update the reasons for Julia (`docs/src/design/why-julia.md`) with the Phase 3 measurements and the costs: first-call latency, memory baseline, and garbage collection with threads.
- Port the Phase 1 eager setup layer in `src/`: CODATA constants (`Units.jl`), conventions (`Conventions.jl`), reaction types (`Types.jl` with `ReactionChannel` to avoid collision with `Base.Channel`), and data containers (`Data.jl`).
- Implement `Quantum.jl`, `Channels.jl`, and exact rational angular coupling tables in `Coupling.jl` with `WignerSymbols.jl` (3j, 6j, 9j, Racah W, Huby Z-bar, and Blatt-Biedenharn Z).
- Implement real and complex Coulomb wave functions, Whittaker shift functions, and piecewise Chebyshev expansions in `Coulomb.jl` with `Arblib.jl` (zero Fortran or `mpmath`).
- Port experimental quadrature and TTIK kinematics (`Experiment.jl`), reaction compilation and smoothness grids (`Compile.jl`), and analytic fold setup (`FoldSpec.jl`).
- Add Phase 1 identity, CPC COULCC oracle, Route A vs Route B, and fold setup tests (`587` assertions total).
- Bootstrap the `Resonax.jl` package at Phase 0 from an earlier Python/JAX prototype.
- Copy the 108 reference fixture files from the prototype (`azure2/`, `coulomb/`, `ci_roundoff/`, `f18_thesis/`) into `test/fixtures/`.
- Add `Documenter.jl` setup in `docs/` and GitHub Actions workflows for Linux CI and docs deployment. CI does not test macOS until release, to keep the number of Actions minutes low.

### Fixed

- `fit` no longer hangs in the trust-region phase when a coupled step pushes a parameter out of the box although its gradient points into the box. Before, the phase held and released the parameter without end and computed a Hessian each time; the iteration limit did not stop it. A synthetic fit with background poles ran for 23 hours before it was stopped. The phase now keeps such a parameter held until the point moves.
- `background_smoothness_penalty` no longer throws `ArgumentError` when the matrix `M_bg⁻¹ dM_bg/dE` at a grid point is not finite (for example after an overflow of `R0 (L - B)`). It now returns `valid = false`, so `fit` rejects the trial point. Before, the error stopped the fit: an 18F fit with half the default `R0` scale reached such a point.
