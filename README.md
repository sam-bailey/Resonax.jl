# Resonax.jl

[![CI](https://github.com/sam-bailey/Resonax.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/sam-bailey/Resonax.jl/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://sam-bailey.github.io/Resonax.jl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`Resonax.jl` is a native Julia package for differentiable R-matrix analysis of nuclear cross sections.

## Status

`Resonax.jl` implements Phase 1 of its [roadmap](https://github.com/sam-bailey/Resonax.jl/issues?q=label%3Aroadmap): the eager setup layer backed by `Arblib.jl` and `WignerSymbols.jl`, with zero Fortran or SymPy dependencies. Phases 2 through 5 will add the parametric forward model, the optimizer, the cold-start search, and the Bayesian sampler. The [design pages](https://sam-bailey.github.io/Resonax.jl/dev/design/overview/) describe the plan.

## Test

Run the package tests with Julia 1.11 or later:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Documentation

Read the development documentation at [https://sam-bailey.github.io/Resonax.jl/](https://sam-bailey.github.io/Resonax.jl/).
