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
  the differentiated log-density.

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

1. **Specialization at run time.** When a user loads a reaction, the sector sizes
   ``(C_s, N_s)`` become type parameters. The compiler then makes stack-allocated,
   unrolled code for each size, with no ahead-of-time table of sizes.
2. **Generic number types.** One implementation runs `Float64`, nested
   `ForwardDiff.Dual`, `Double64` and `Arblib.jl` balls.
3. **Open-world inference.** A user prior written in Julia compiles into the same
   gradient kernel that `AdvancedHMC.jl` and `Pigeons.jl` use, with no foreign
   function calls.
4. **Simple distribution.** `Arblib.jl` replaces the Fortran Coulomb code and
   `WignerSymbols.jl` replaces SymPy. Both install as prebuilt artifacts on Linux,
   macOS and Windows.

## Costs

- **Users must install Julia.** Many experimental groups use Python notebooks. A thin
  `PythonCall.jl` wrapper or a command-line tool can add Python access later.
- **First-call latency.** Without precompilation, nested types can take 10 s to 20 s
  to compile. The `PrecompileTools.jl` workload keeps the first fit near 1 s to 2 s.
