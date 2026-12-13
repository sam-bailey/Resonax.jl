# Why Julia

`Resonax.jl` grew from an earlier Python/JAX prototype. JAX and XLA suit large,
uniform tensor programs. Multi-channel R-matrix analysis has the opposite shape, so
the package moved to native Julia.

## What R-matrix analysis needs

- **Many small, unequal matrices.** A large analysis has about 10 ``J^\pi`` sectors
  with ``C_s \le 9`` channels and ``N_s \le 6`` levels. Each energy point solves
  complex systems from ``1 \times 1`` to ``9 \times 9``. Such small kernels do not
  fill GPU lanes, and whole-graph compilers unroll every sector into one large
  program.
- **`Float64` or better.** Levels with ``\Gamma \le 1`` keV need `Float64`. Some
  valleys need more precision. Most accessible GPUs run `Float64` much slower than
  `Float32`.
- **Independent fits.** Candidate schemes in `explore` follow different paths, so a
  lockstep batch leaves most of its work unused.
- **Fast sequential steps for MCMC.** Each chain takes its leapfrog steps one after
  another, so the time for one gradient sets the run time.
- **User code in the model.** Users need their own priors and nuisance models inside
  the log-density.

## Prototype measurements

These numbers come from the Python/JAX prototype on a 312-parameter analysis and a
13-parameter test case. They show the size of the problem. They are not `Resonax.jl`
benchmarks.

| Measurement | Value |
|---|---|
| XLA compile share of a small second-order fit | 99.4 % (44.8 s compile, 0.27 s run) |
| Memory to assemble the 312-parameter Hessian | 5.5 GB, after 286 s of compile time |
| Unused lane work in a batched `explore` generation on a GPU | 86 % |
| Time for one `Float64` gradient on CPU | 146 ms (about 20 h for 500 000 HMC steps) |

## What Julia gives

1. **Native speed for small dense kernels.** The derivative engine uses preallocated
   buffers, a small in-place LU and BLAS products (see [Overview](overview.md)). On
   the 18F start point (``n = 312``, 917 data points, 1 BLAS thread):

   | Evaluation | Time | Allocated |
   |---|---|---|
   | Value | 0.069 s | 27 MiB |
   | Gradient | 0.15 s | 42 MiB |
   | Hessian | 1.5 s | 339 MiB |

   `benchmark/derivatives.jl` gives these numbers. The prototype needed 5.5 GB and
   286 s of compile time to assemble the same Hessian.
2. **An exact test oracle.** The generic forward model accepts any `T <: Number`.
   Thus `ForwardDiff` on the whole objective gives exact derivatives. The tests
   compare each analytic adjoint and tangent of the derivative engine with them, to
   about ``10^{-13}``.
3. **Generic number types in the forward model.** The same code runs `Float64`,
   `ForwardDiff.Dual`, `Double64` (`DoubleFloats.jl`) and `Arblib.jl` balls, for badly
   conditioned valleys and certified results.
4. **Eager setup without external tools.** `Arblib.jl` replaces the Fortran Coulomb
   code and `WignerSymbols.jl` replaces SymPy. Both install as prebuilt artifacts on
   Linux, macOS and Windows.
5. **Inference packages.** `AdvancedHMC.jl` and `Pigeons.jl` (stepping-stone
   evidence) run in the same process as the model. A user prior written in Julia adds
   to the log-density with no foreign function calls.
6. **Fast changes to the numerical design.** A change to the model or to the
   derivatives can be tried and checked against the oracle in one session.

```@raw html
<!-- TODO: Check item 5 against the Phase 5 implementation (#5, #11). -->
```

## Costs

- **Users must install Julia.** Many experimental groups use Python notebooks. See
  [#9](https://github.com/sam-bailey/Resonax.jl/issues/9) for Python access.
- **First-call latency.** The target is package load plus a first fit in about 1 s
  to 2 s. Without a precompile workload, the 18F problem build takes 14 s and the
  first Hessian call takes 23 s. The `PrecompileTools.jl` workload must close this
  gap.
- **Memory baseline.** Julia itself has a peak resident set size (RSS) of 215 MiB.
  After `using Resonax` the peak RSS is 436 MiB, before any fit. Speed and accuracy
  have priority over memory use, but the package keeps memory use low.
- **Garbage collection and threads.** The Julia garbage collector stops all threads.
  Code that allocates much memory therefore scales badly on many threads. The fit
  loop must reuse its workspaces and not allocate.

```@raw html
<!-- TODO: Revise "Users must install Julia" when Python access is decided (#9). -->
<!-- TODO: Replace the first-call numbers with the time of the first 18F fit after
the PrecompileTools workload of the Phase 3 solver (#3). -->
<!-- TODO: Add the measured 8-thread speed-up of Gate 4 (#4). -->
```
