# Search and inference

Status: planned ([Phase 4](https://github.com/sam-bailey/Resonax.jl/issues/4) and
[Phase 5](https://github.com/sam-bailey/Resonax.jl/issues/5)).

## Asynchronous `explore`

`explore` searches for level schemes from cold starts. The candidate schemes differ
in structure (number of levels, ``J^\pi`` assignments). They hit different bounds,
reject different trial points and take different numbers of steps. A lockstep batch
therefore wastes most of its work while it waits for the slowest member.

`explore` uses an asynchronous island pool on Julia threads (`Threads.@spawn`):

- Each worker takes a `(structure, start)` task from a queue and reuses its own
  thread-local workspace.
- The worker runs a short screen fit, then a trust-region polish, then checks
  `fold_diagnostics`.
- The worker updates an archive with one niche for each `(n_levels, J^pi)`
  structure. The user can pin levels.
- No worker pads a matrix or waits for another worker.

## Multi-basin Bayesian inference

After `explore` finds the basins, the user can sample the posterior in each basin and
weigh the basins against each other. This lives in the package extension
`ResonaxBayesExt` (`TransformVariables.jl`, `AdvancedHMC.jl`, `Pigeons.jl`).

- **No label switching.** In each sector with more than one level, an ordered
  transform keeps ``\tilde{E}_{s,1} < \tilde{E}_{s,2} < \dots``. The sign of each
  level's amplitude in its primary entrance channel is fixed. This removes the
  ``N_s!\, 2^{N_s}`` copies of each mode.
- **Preconditioned NUTS.** Each chain starts at the basin optimum
  ``\hat{\theta}_m``. The inverse mass matrix is ``(|H_m| + \epsilon I)^{-1}``,
  mapped through the Jacobian of the transform.
- **User priors in Julia.** A prior or a calibration model (for example
  Porter-Thomas widths, Wigner spacings or hierarchical normalizations) is a plain
  Julia function. It compiles into the same gradient as the likelihood.
- **Basin weights.** Laplace and BIC estimates are available directly after
  `explore`. For full weights, `Pigeons.jl` parallel tempering with stepping-stone
  integration estimates ``\log Z_m`` for basins of different dimension. This runs
  only if at least one scheme passes a posterior-predictive check.
