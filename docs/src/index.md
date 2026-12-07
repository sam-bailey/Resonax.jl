# Resonax.jl

`Resonax.jl` is a native Julia package for differentiable R-matrix analysis of nuclear cross sections. It replaces the Python prototype in `sam-bailey/jaxrmat` (cutover commit `b047094d5d29609031ec34f690b9ca0d74d6d7c1`).

## Status

This repository is at Phase 0 of the migration roadmap. It contains the package structure, the copied reference fixtures, the AZURE2 container files, the documentation setup, and the CI workflows.

The next phases implement the package in sequence:

1. **Phase 1:** Eager setup layer with `Arblib.jl` Coulomb functions and `WignerSymbols.jl` coupling tables.
2. **Phase 2:** Parametric `Model{T <: Number}` forward pass on `StaticArrays.jl`, rational Brune solves, and analytic resolution folds.
3. **Phase 3:** Sector-factored `ForwardDiff.jl` derivatives and Saddle-Free Trust-Region Newton optimization.
4. **Phase 4:** Asynchronous multi-island `explore` search and a pure-Julia AZURE2 `.azr` reader.
5. **Phase 5:** Multi-basin Bayesian MCMC (`AdvancedHMC.jl` and `Pigeons.jl`) in `ResonaxBayesExt`.

## Quick check

Run the package test suite with Julia 1.11 or later:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Module reference

```@docs
Resonax
```
