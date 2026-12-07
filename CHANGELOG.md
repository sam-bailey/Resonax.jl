# Changelog

This file records the notable changes to `Resonax.jl` in [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

## [Unreleased]

### Added

- Bootstrap the `Resonax.jl` package at Phase 0 from `sam-bailey/jaxrmat` commit `b047094d5d29609031ec34f690b9ca0d74d6d7c1`.
- Add MIT `LICENSE`, `Project.toml`, `CITATION.cff`, `src/Resonax.jl`, and `test/runtests.jl`.
- Copy the 108 reference fixture files from `jaxrmat` (`azure2/`, `coulomb/`, `ci_roundoff/`, `f18_thesis/`) into `test/fixtures/`.
- Add the pinned AZURE2 container files in `containers/` and the runner script `tools/azure2/run-azure2`.
- Add `Documenter.jl` setup in `docs/` and GitHub Actions workflows for Linux and macOS CI and docs deployment.
