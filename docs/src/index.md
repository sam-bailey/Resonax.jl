# Resonax.jl

`Resonax.jl` is a native Julia package for differentiable R-matrix analysis of nuclear cross sections. The [Design](design/overview.md) section explains how it works.

## Status

`Resonax.jl` now implements Phase 1 of the [roadmap](https://github.com/sam-bailey/Resonax.jl/issues?q=label%3Aroadmap). It provides the eager setup layer backed by `Arblib.jl` and `WignerSymbols.jl`, with zero Fortran or SymPy dependencies:

- Physical constants, reaction types (`Particle`, `ChannelPair`, `ReactionChannel`, `Level`, `Background`, `Reaction`), and `Dataset` / `Resolution` containers. `ReactionChannel` replaces the Python `Channel` name to keep `Base.Channel` available.
- Quantum selection rules (`SpinParity`), channel kinematics, and exact angular coupling (`WignerSymbols.jl` 3j, 6j, 9j, Racah W, Huby Z-bar, and Blatt-Biedenharn Z coefficients).
- Open and complex Coulomb wave functions and closed Whittaker shift functions (`Arblib.jl`), plus piecewise Chebyshev energy expansions (`CoulombExpansion`).
- Experimental quadrature and TTIK resolution (`Experiment.jl`), reaction compilation (`compile_reaction`), background smoothness grids (`build_background_smoothness`), and analytic fold setup (`build_analytic_fold`).

Phases 2 through 5 will implement the parametric forward pass, the trust-region optimizer, the cold-start search, and the Bayesian sampler.

## Quick check

Run the package test suite with Julia 1.11 or later:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Module reference

```@docs
Resonax
```
