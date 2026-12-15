# Optimizer

Status: in progress ([Phase 3](https://github.com/sam-bailey/Resonax.jl/issues/3)).
The `Problem` layer, the fit objective, the sector-factored derivatives and the local
solver are done. The 18F item of Gate 3 does not pass yet
([#25](https://github.com/sam-bailey/Resonax.jl/issues/25)).

## Problem and objective

`Problem(reaction, datasets)` (`src/Problem.jl`) compiles a reaction together with
its data. The free parameters form one flat vector ``x`` in physical units, in the
form of the reaction (formal or observed). Each sector gives its energies, then its
amplitudes channel by channel, then the ``R_0`` upper triangle, then the ``R_1``
diagonal. `Problem` stores the bounds of ``x`` and a scale for each entry: 10 keV
for an energy, a tenth of the Wigner limit for an amplitude, and 0.25 or 0.1 for
``R_0`` and ``R_1`` (smaller where the bound is small). The solver works in
``u = x / \mathrm{scale}``.

`Problem` groups the data before it evaluates them:

- Unfolded datasets share one T-matrix pass (`UnfoldedBatch`).
- Under `fold = :analytic`, folded datasets that overlap share one analytic fold
  window, if the joint window needs at most 16 more remainder nodes.
- Under `fold = :quadrature`, each folded dataset uses Gauss-Hermite nodes.

The fit minimizes the objective

```math
f(x) = \chi^2(x) - w_B \sum_s \log\det N_s(x) + P_{\mathrm{smooth}}(x; w_S).
```

The Brune term applies only if ``N_s`` depends on a free parameter: an observed
sector with at least two levels and a free energy, amplitude or ``R_1``. A point is
outside the domain if a Brune matrix ``N_s`` is not positive definite or the
smoothness grid reaches its wall. The solver must reject such a point.

The functions of ``x`` accept any `T <: Real`, so nested `ForwardDiff.Dual` gives
exact gradients and Hessians. On the three small Gate 3 cases (`12C`, `A4`, `14N`),
chi-squared and the predictions agree with the `jaxrmat` prototype to ``10^{-11}``
relative (`test/test_problem.jl`).

## Sector-factored derivatives

A large analysis has many parameters, but each ``J^\pi`` sector depends only on its
own parameters. The optimizer uses this structure at the boundary of the sector
transition matrices ``T_s``.

1. **The fold is linear in the sector amplitudes.** The contours stay fixed for the
   derivatives (see [Forward model](forward-model.md)). Thus each folded residual
   ``r_m(\theta)`` is a fixed linear map over the bilinear products
   ``\sum_{s, s'} T_s(\theta_s)^T B_m^{(s, s')} \tilde{T}_{s'}(\theta_{s'})``.
2. **First derivatives, one sector at a time.** ``T_s`` depends only on its own
   ``n_s`` parameters. Chunked `ForwardDiff` on each sector gives all
   ``\partial T_s / \partial \theta_i`` in ``\sum_s n_s`` single-sector passes. A
   whole-model pass needs ``n \times`` (number of sectors) passes. On an analysis
   with 10 sectors and 312 parameters, this is 10 times fewer passes.
3. **No second-order AD across sectors.** If ``i`` and ``j`` belong to different
   sectors, ``\partial^2 T / \partial \theta_i \partial \theta_j = 0``. Each
   cross-sector Hessian entry thus comes from products of first derivatives only.
4. **Second-order AD only inside each sector.** Compute the cotangent
   ``\bar{T}_s = \partial \chi^2 / \partial T_s`` once. The remaining curvature,
   ``\sum_s \big(\operatorname{Re}\langle \bar{T}_s, \partial^2 T_s / \partial \theta_s^2 \rangle + \nabla^2 P_s(\theta_s)\big)``,
   is block-diagonal by sector. It holds the narrow-peak curvature, the Brune
   barrier and the smoothness penalty.

Graph coloring of scalar Hessian-vector products does not work here. Cross sections
mix sectors through interference (``B_m^{(s, s')} \neq 0`` for ``s \neq s'``).

### Implementation

`_sector_derivatives(p, x; brune_weight, smoothness_weight, hessian = true)` in
`src/optimize/SectorDerivatives.jl` returns the value, the gradient and, on request,
the Hessian of the fit objective. `_sector_derivatives!(ws, x; ...)` does the same
with a workspace `_DerivWorkspace(p)`, which the solver keeps for the whole fit. The
workspace holds the buffers of each sector and each data group, and the data that do
not depend on ``x``: the linearization of the real-axis groups and, for an analytic
fold, the remainder nodes with their Coulomb values and form terms. With
`gradient = false` the function gives only the value, for trial points. It follows
these steps:

1. **Linearize each data group at the primal point.** Collect the nodes where the
   group evaluates ``t`` and ``\tilde{t}``: real energies, or the circle and
   remainder energies of an analytic fold. Store the parameter-free data at each
   node: Coulomb values, Coulomb phases, the fold geometry (`_fold_geometry`) and the
   half widths. Each output is then
   ``\sigma_q = \operatorname{Re} \sum_p A_{qp} E_p`` with the form
   ``E_p = g_p \big(t^T N_p \tilde{t} + r_p - (u_p \cdot \tilde{t} - v_p \cdot t) / 2i\big)``
   (`_form_terms`). ``A`` is a sparse complex matrix, or for an analytic fold one
   dense block for each angle (`_FoldOp`). It holds the acceptance, convolution,
   kernel or fold weights and the unit scale. A contour node needs ``t`` at ``z``
   and at the mirror point ``\bar{z}``; a real node needs one evaluation, because
   there ``\tilde{t} = \bar{t}``.
2. **Adjoint.** With ``w = 2 r / \sigma_{\text{data}}``, the cotangents
   ``a = A^T w``, ``\bar{T} = \sum_p a_p \partial E_p / \partial t`` and
   ``\bar{\tilde{T}} = \sum_p a_p \partial E_p / \partial \tilde{t}`` are fixed numbers.
3. **One response for all paths.** On the real axis, on the fold contour and at the
   mirror points, the block of sector ``s`` is ``t_s = c + \kappa \odot X``. Here
   ``c`` and ``\kappa`` are fixed at each node, and ``X`` is the reduced R-matrix
   response
   ``X = B^{-1} R + G D^{-1} G^T`` with ``B = I - R\,\mathrm{diag}(L)``,
   ``G = B^{-1} g`` and ``D = M - e N - i\Delta - g^T \mathrm{diag}(L)\, G``.
   The small real matrices ``Z_s = (M, N, g, R_0, r_1)`` carry all the parameter
   dependence: Brune's ``(M, N, g_\text{eff})`` for an observed sector, and
   ``(\mathrm{diag}\,E_\lambda, I, \gamma)`` with ``\Delta = \mathrm{diag}\,h`` for a
   formal sector (`src/optimize/ResponseAdjoint.jl`). The data use only the rows
   of the entrance channels, so the kernels compute only these rows of ``X``
   (``n_\text{in} \le 2`` rows on 18F).
4. **Gradient by an analytic adjoint.** At each node, one reverse pass through the
   response, with one inverse of ``B`` and one of ``D``, gives the cotangent
   ``\bar{Z}_s``. The sum over the nodes is chained to ``\theta_s`` with
   `ForwardDiff` on the small map ``\theta_s \to Z_s``:
   ``\psi_s(\theta_s) = \operatorname{Re}\langle \bar{Z}_s, Z_s(\theta_s)\rangle + P_s(\theta_s) - w_B \log\det N_s``.
   The gradient of ``\psi_s`` is the objective gradient in ``\theta_s``. The cost is a
   few primal passes, independent of ``n_s``. The primal pass of a gradient keeps
   ``B^{-1}``, ``G``, ``D^{-1}`` and ``S`` of each evaluation (about 5 KiB for each
   node of a 9-channel sector, 30 MiB on 18F), so that the adjoint does not compute
   them again. The Hessian path computes them again in its own pass.
5. **Hessian.** The tangents ``\dot{X}`` along all ``n_s`` directions reuse the
   inverses of ``B`` and ``D``. They give:
   - the Jacobian ``J`` of the outputs and the Gauss-Newton term ``2 J_w^T J_w``;
   - the bilinear term ``2 \operatorname{Re} \sum_p a_p g_p (\partial t)^T N_p (\partial \tilde{t})``,
     computed by blocks of sectors;
   - the second-order term ``\operatorname{Re}\langle \bar{X}, \partial^2 X\rangle``.
     Each product and each solve of the response adds
     ``\langle \lambda, U_a V_b + U_b V_a\rangle`` (``\lambda`` its adjoint,
     ``U, V`` its input tangents). With the entrance-row reduction this gives three
     terms of the form ``U \odot V``. ``\dot{R}`` has at most two entries along a
     background direction and is zero along a level direction, so the products
     with ``\dot{R}`` are sparse. The identity
     ``\operatorname{Re}(U^T V) = [\operatorname{Re} U; \operatorname{Im} U]^T [\operatorname{Re} V; -\operatorname{Im} V]``
     collects the terms of many nodes in one real matrix product.
   The `ForwardDiff.hessian` of ``\psi_s`` adds the part from ``\partial^2 Z_s`` and
   from the Brune barrier. `ForwardDiff` uses a fixed chunk size (4 or 8, with
   padding), so that it compiles ``\psi_s`` twice and not once for each sector
   size. The smoothness penalty has analytic Daleckii-Krein derivatives
   (`src/optimize/SmoothnessDerivatives.jl`).

The function checks the domain first: the Brune barrier and the smoothness penalty
must be finite. Outside the domain it does not evaluate the forward model and it
returns `valid = false` and `value = Inf`.

The tests compare the value, the gradient and the Hessian with `ForwardDiff` on the
whole objective. They agree to rounding (relative norm ``\le 2 \times 10^{-12}``)
for the analytic fold, the quadrature fold, acceptance windows, correlated kernels,
unfolded batches and two exit pairs.

### Threads

The value and the gradient use all Julia threads (start Julia with
`--threads=auto`). The sectors are independent until the data groups join them, so
the threads share the work by sectors:

- the pole search, and the primal pass with the input fill, for each sector;
- the adjoint and the chain rule to ``\theta_s`` for each sector;
- the Coulomb values and the Gaussian kernel at the contour points, and the
  cotangents of the nodes, by blocks of points (`src/Threading.jl`).

Each task writes only to the buffers of its sector or of its points, and every sum
keeps its order. The results thus do not depend on the number of threads: the tests
compare a run on 2 threads with a run on 1 thread to the last bit. The Hessian path
uses one thread.

`benchmark/derivatives.jl` times the three evaluations on the 18F start point
(``n = 312``) and gives the cost ratios that set the Hessian-refresh policy of the
solver. The tests do not run it. Medians of 15 calls on 2 cores:

| code | threads | value | gradient | Hessian |
|---|---|---|---|---|
| before the cache and the threads | 1 | 76.4 ms | 161.8 ms | 1.47 s |
| with the cache and the threads | 1 | 67.7 ms | 117.8 ms | 1.48 s |
| with the cache and the threads | 2 | 46.7 ms | 90.2 ms | 1.50 s |

## Local solver

Pure Gauss-Newton misses narrow-peak curvature. At a peak,
``\partial r / \partial E \approx 0``, so ``(2 J^T J)_{EE} \approx 0``, but the
residual term ``2 \sum_m r_m \partial^2 r_m / \partial E^2`` is large. The solver
thus uses exact Hessians, or BFGS models of them, and not Gauss-Newton.

`fit(p; chi2_tol = 0.01)` in `src/optimize/Fit.jl` runs the solver and returns a
`FitResult`. It works in scaled coordinates ``u = x / \text{scale}``. Each
continuation stage has two phases:

- **Quasi-Newton phase.** BFGS with a strong-Wolfe line search moves the fit from
  the start point to the region of a minimum (`src/optimize/LineSearch.jl`).
- **Trust-region phase** (last stage only). A periodic Saddle-Free Trust-Region
  Newton method with damped BFGS checks the stop rule with exact Hessians and ends
  the fit at the minimum.

### Quasi-Newton phase

The 18F problem showed that a trust-region method with exact Hessians spends most of
its cost far from the minimum (measurements in
[#25](https://github.com/sam-bailey/Resonax.jl/issues/25)):

- The quadratic model of chi-squared is good only for steps up to about 1 to 2
  scaled units, and the path from the start to a minimum is 70 to 110 units long. An
  exact Hessian at every step still needs hundreds of steps, and a Hessian costs
  about 11 gradients.
- A diagonal (ellipsoidal) trust region, a curvature correction of the step and a
  re-solve of the background terms after each step did not make the steps longer.
- BFGS with a line search accepts its first trial step at almost every iteration, so
  an iteration costs about one evaluation of the value and the gradient. From the
  18F start it reaches chi-squared 2354 (24 of 24 poles) after 1125 iterations and
  205 s. The trust-region solver alone reaches 2373 after 900 iterations and 610 s.

The phase follows the SciPy BFGS of the prototype:

1. Start from ``W = I`` on the walk set, or from the model of the previous stage.
   The first trial step of a new model expects the decrease ``\|g\|/2`` of a linear
   model (the SciPy rule); after that, it expects twice the last decrease, at most a
   unit step.
2. Search along ``d = -W g`` for a step that satisfies the strong Wolfe conditions
   with ``c_1 = 10^{-4}`` and ``c_2 = 0.9`` (Nocedal and Wright, Algorithms 3.5 and
   3.6). The trial points are projected onto the bounds. A point outside the valid
   domain counts as a step that is too long.
3. Update the inverse model with the BFGS formula. Skip the update when
   ``s^T y \le 10^{-10} \|s\| \|y\|``.
4. When the line search fails, start again from ``W = I``. When it fails with
   ``W = I``, the phase ends.
5. Hold and release parameters at the bounds as in the trust-region phase. A held
   parameter leaves ``W`` with the Schur downdate. A released parameter joins with
   unit curvature.
6. Stop when ``\tfrac{1}{2} g^T W g`` is less than the tolerance of the stage.

### Trust-region phase

Earlier tests on a 312-parameter analysis set these requirements for the steps with
exact Hessians:

- An isotropic shift ``(H + \lambda I)^{-1}`` must exceed the most negative
  eigenvalue. That shift also suppresses the flat modes of broad levels.
- Undamped Saddle-Free Newton cuts iterations, but near-zero modes need
  trust-region damping.

The phase is a periodic Saddle-Free Trust-Region Newton method with Dual-Powell
BFGS:

1. **Saddle-free trust-region step at each Hessian refresh.** Refresh the exact
   free-subspace Hessian ``H = Q \Lambda Q^T`` at the start of the phase, every
   ``K`` accepted steps (`refresh_every`, default 10), after two rejected BFGS steps
   in a row, and before the stop rule ends a stage. Set
   ``|\Lambda|_i = \max(|\lambda_i|, \epsilon)`` with
   ``\epsilon = 10^{-10} \max(\max_i |\lambda_i|, 1)`` and solve for ``\mu \ge 0``:

   ```math
   p(\mu) = -Q (|\Lambda| + \mu I)^{-1} Q^T g, \qquad \|p(\mu)\|_2 \le \Delta .
   ```

   Because ``|\Lambda|`` is positive definite, ``\mu`` only limits near-zero modes.
   Narrow levels take Newton steps and broad levels move freely. The floor
   ``\epsilon`` is small on purpose. The trust radius limits the step along flat
   directions. A larger floor makes flat directions look stiff, and the stop rule
   then ends the fit too early (the 12C case stopped 0.56 above its minimum with a
   floor that grew with the gradient).
2. **Damped BFGS between refreshes.** Start from ``B_0 = Q |\Lambda| Q^T`` and take
   dogleg steps inside ``\Delta``. ``B_0`` does not include ``\mu``: the trust
   radius already limits the step, and with ``\mu`` the model underestimates the
   remaining decrease. Apply Powell damping
   (``s^T \tilde{y} \ge 0.2\, s^T B_k s``). Skip the update when
   ``\tilde{y}^T W_k \tilde{y} / (s^T \tilde{y}) > 5``, so that short steps at
   bounds do not spoil the model. A rejected trial point also updates the model,
   because its gradient measures the curvature along the step.
3. **Trust radius.** Accept a trial point when the objective decreases and
   ``\rho > 10^{-4}``, with ``\rho`` the ratio of the actual to the predicted
   decrease. If ``\rho < 0.25``, set ``\Delta \leftarrow 0.25 \|s\|``. If
   ``\rho > 0.75`` and the step reached the boundary, double ``\Delta``. The first
   radius is the length of the full model step.
4. **Active set.** A parameter is held when it is at a bound and the gradient points
   out of the box, or when a step stops at its bound. If a bound locks a parameter,
   project the inverse Hessian with the Schur downdate
   ``W_{FF} - W_{FA} W_{AA}^{-1} W_{AF}``, which is the inverse of ``B_{FF}``. A
   held parameter is released when its gradient points back into the box. It joins
   the model uncoupled, with the curvature ``\max(|H_{ii}|, 10^{-5})`` of the last
   exact Hessian. A coupled model step can push a parameter out of the box although
   its gradient points into the box. When a step stops at once at the bound of such
   a parameter, the stop rule does not release it again until the point moves.
   Without this rule the stage holds and releases the parameter without end and
   computes a Hessian each time, but takes no step, so the iteration limit does not
   stop it.
5. **Stop rule and domain rejection.** Stop when the expected gain
   ``\tfrac{1}{2} g^T |H|^{-1} g`` of an exact model is less than
   ``\mathrm{chi2\_tol} \cdot \max(1, \chi^2/\mathrm{dof})`` (default
   `chi2_tol = 0.01`). A BFGS model that expects less than this triggers a refresh
   first. If `brune_log_det` is not finite or the smoothness grid is not valid,
   reject the trial point and set ``\Delta \leftarrow 0.25 \min(\Delta, \|s\|)``.
   Check `fold_diagnostics` at the final point (`FitResult.fold_ok`).

### Continuation stages

The fit runs two stages with the Brune barrier weight and the smoothness weight
``(1, 500)`` and then ``(0.1, 50)``, as in the prototype. The first stage holds the
levels and the background firmly while the poles settle. It stops at an expected
gain of ``\max(\mathrm{chi2\_tol}, 1) \cdot \max(1, \chi^2/\mathrm{dof})``. As in
the prototype, each stage can use half of the iterations that are left
(`max_iterations`, default 3000), and each stage passes its BFGS model to the next. A
problem without a variable Brune matrix or a smoothness penalty runs one stage.

The stage schedule changes the minimum that the fit reaches. On 18F a first stage
of 75 trust-region steps led to chi-squared 2446 after 845 steps; a first stage of
500 steps led to 2373 after 900 steps.

On the 18F start point (``n = 312``, one thread) the warm fit converges to
chi-squared 2304.1 after 1868 iterations: 1916 evaluations of the value and the
gradient and 68 Hessians, in 440 s. At the end point all 24 poles are found, the
remainder tail is below ``10^{-11}`` and the Brune matrix is positive definite.
In a second run with timestamps (422 s in all), chi-squared first gets below the
Gate 3 target 2338.85 after 1147 iterations and 195 s, near the end of the
quasi-Newton phase (199 s). The trust-region phase takes the remaining 224 s and
lowers chi-squared to 2304.1.
With 2 threads (2 cores) the same fit takes 285 s (0.153 s for each iteration). The
path and the end point do not change, because the threads do not change the results.
The fit can also reach a lower minimum in which the 2- sector has one pole more than
it has levels (#25); the fold diagnostics then fail.

The Phase 3 issue gives the accuracy and speed targets.

```@raw html
<!-- TODO: The 18F gate of Phase 3 does not pass yet (#25). Revise this section when
the solver changes to reach it, and add the measured 18F results. -->
```
