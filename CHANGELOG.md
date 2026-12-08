# Changelog

This file records the notable changes to `Resonax.jl` in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [Unreleased]

### Added

- Add design documentation (`docs/src/design/`): layers, the rational Brune solve, sector-factored derivatives, the trust-region solver, `explore`, multi-basin inference, and the reasons for Julia.
- Port the Phase 1 eager setup layer in `src/`: CODATA constants (`Units.jl`), conventions (`Conventions.jl`), reaction types (`Types.jl` with `ReactionChannel` to avoid collision with `Base.Channel`), and data containers (`Data.jl`).
- Implement `Quantum.jl`, `Channels.jl`, and exact rational angular coupling tables in `Coupling.jl` with `WignerSymbols.jl` (3j, 6j, 9j, Racah W, Huby Z-bar, and Blatt-Biedenharn Z).
- Implement real and complex Coulomb wave functions, Whittaker shift functions, and piecewise Chebyshev expansions in `Coulomb.jl` with `Arblib.jl` (zero Fortran or `mpmath`).
- Port experimental quadrature and TTIK kinematics (`Experiment.jl`), reaction compilation and smoothness grids (`Compile.jl`), and analytic fold setup (`FoldSpec.jl`).
- Add Phase 1 identity, CPC COULCC oracle, Route A vs Route B, and fold setup tests (`587` assertions total).
- Bootstrap the `Resonax.jl` package at Phase 0 from an earlier Python/JAX prototype.
- Copy the 108 reference fixture files from the prototype (`azure2/`, `coulomb/`, `ci_roundoff/`, `f18_thesis/`) into `test/fixtures/`.
- Add `Documenter.jl` setup in `docs/` and GitHub Actions workflows for Linux CI and docs deployment. CI does not test macOS until release, to keep the number of Actions minutes low.
