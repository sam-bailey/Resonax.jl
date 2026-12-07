# Resonax.jl

[![CI](https://github.com/sam-bailey/Resonax.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/sam-bailey/Resonax.jl/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://sam-bailey.github.io/Resonax.jl/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`Resonax.jl` is a native Julia package for differentiable R-matrix analysis of nuclear cross sections.

## Status

`Resonax.jl` is in Phase 0 of the migration from `sam-bailey/jaxrmat` (cutover commit `b047094d5d29609031ec34f690b9ca0d74d6d7c1`). This repository now holds the package skeleton, the copied reference fixtures, the AZURE2 container files, the `Documenter.jl` setup, and the CI workflows. Phases 1 through 5 will port the physics engine, the optimizer, the cold-start search, and the Bayesian sampler.

## Test

Run the package tests with Julia 1.11 or later:

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Documentation

Read the development documentation at [https://sam-bailey.github.io/Resonax.jl/](https://sam-bailey.github.io/Resonax.jl/).
