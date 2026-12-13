# Changelog

This file records the notable changes to `Resonax.jl` in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [Unreleased]

### Added

- Add `Problem(reaction, datasets; fold = :analytic)` (`src/Problem.jl`): the flat free-parameter vector with names, bounds and scales, data groups that share analytic fold windows or T-matrix passes, `chi2`, `value_and_gradient`, `residuals`, `predict`, `report` (`Report`), `fold_diagnostics`, `params_at` and `reaction_at`. Add the internal fit objective (chi-squared, Brune `log det N` barrier and smoothness penalty) for the Phase 3 solver.
- Add the three small Gate 3 fit problems (`12C`, `A4`, `14N`) from the `jaxrmat` prototype to `test/fixtures/optimizer/`, with the script that wrote them (`tools/jaxrmat/`).
- Add sector-factored derivatives of the fit objective (`src/optimize/SectorDerivatives.jl`, `src/optimize/ResponseAdjoint.jl`): an analytic adjoint and analytic tangents through the reduced R-matrix response, chained to the parameters with `ForwardDiff` on the small per-sector matrices. The Hessian adds the Gauss-Newton term, the cross-sector bilinear term and the exact second-order term. On the 18F problem (n = 312) the gradient takes 1.2 s and the Hessian 10.6 s. Points outside the Brune domain are rejected before the forward pass.
- Add `SparseArrays` as a dependency.
- Add `DiffResults` as a dependency, so that one `ForwardDiff` pass gives the value and the gradient.

- Add design documentation (`docs/src/design/`): layers, the rational Brune solve, sector-factored derivatives, the trust-region solver, `explore`, multi-basin inference, and the reasons for Julia.
- Port the Phase 1 eager setup layer in `src/`: CODATA constants (`Units.jl`), conventions (`Conventions.jl`), reaction types (`Types.jl` with `ReactionChannel` to avoid collision with `Base.Channel`), and data containers (`Data.jl`).
- Implement `Quantum.jl`, `Channels.jl`, and exact rational angular coupling tables in `Coupling.jl` with `WignerSymbols.jl` (3j, 6j, 9j, Racah W, Huby Z-bar, and Blatt-Biedenharn Z).
- Implement real and complex Coulomb wave functions, Whittaker shift functions, and piecewise Chebyshev expansions in `Coulomb.jl` with `Arblib.jl` (zero Fortran or `mpmath`).
- Port experimental quadrature and TTIK kinematics (`Experiment.jl`), reaction compilation and smoothness grids (`Compile.jl`), and analytic fold setup (`FoldSpec.jl`).
- Add Phase 1 identity, CPC COULCC oracle, Route A vs Route B, and fold setup tests (`587` assertions total).
- Bootstrap the `Resonax.jl` package at Phase 0 from an earlier Python/JAX prototype.
- Copy the 108 reference fixture files from the prototype (`azure2/`, `coulomb/`, `ci_roundoff/`, `f18_thesis/`) into `test/fixtures/`.
- Add `Documenter.jl` setup in `docs/` and GitHub Actions workflows for Linux CI and docs deployment. CI does not test macOS until release, to keep the number of Actions minutes low.
