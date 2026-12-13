# Forward model

Status: in progress ([Phase 2](https://github.com/sam-bailey/Resonax.jl/issues/2)).

## Rational Brune R-matrix solve

Users give level parameters in the observed (Brune) form: energies ``\tilde{E}`` and
reduced-width amplitudes ``\tilde{g}``. The usual method converts them to formal
parameters with the generalized eigenproblem ``M a = E N a`` at each evaluation. That
method has two problems:

- LAPACK `eigen` accepts only hardware floats, not `ForwardDiff.Dual`.
- Eigenvector derivatives are singular when two formal energies cross.

`Resonax.jl` removes the eigensolve from the differentiated path. The eigenvectors
satisfy ``M a = N a \Lambda`` with ``\Lambda = \operatorname{diag}(E_1, \dots, E_N)``
and ``a^T N a = I_N``. Thus ``N = a^{-T} a^{-1}`` and
``M = a^{-T} \Lambda a^{-1}``, and

```math
a (\Lambda - E I_N)^{-1} a^T = (M - E N)^{-1}.
```

Brune's effective amplitudes are
``g_{\mathrm{eff}} = \tilde{g} - R_{\mathrm{bg}}(\tilde{E})\big(S(\tilde{E}) - B\big)\tilde{g}``,
with ``\gamma = g_{\mathrm{eff}} a``. The sector R-matrix then follows directly from
the observed parameters:

```math
R_s(E) = R_{\mathrm{bg}, s}(E) + g_{\mathrm{eff}, s} (M_s - E N_s)^{-1} g_{\mathrm{eff}, s}^T .
```

This formula needs one small ``N_s \times N_s`` linear solve, for real or
complex ``E``. It is a rational function of ``(\tilde{E}, \tilde{g}, R_0, R_1)``. It
stays analytic where eigenvalues cross, needs no LAPACK, and differentiates to any
order under nested `ForwardDiff.Dual`. The generalized `eigen(M_s, N_s)` runs only
outside AD, for pole seeds and for `observed_levels`.

The same solve gives `brune_log_det`, the ``\log\det N_s`` term that the optimizer
uses as a barrier.

## Formal-parameter derivatives

If a sector uses formal parameters, let
``\tilde{\gamma}_\lambda(E) = \gamma_\lambda / (E_\lambda - E)``. Then

```math
\frac{\partial R_s}{\partial E_\lambda} = -\tilde{\gamma}_\lambda \tilde{\gamma}_\lambda^T,
\qquad
\frac{\partial R_s}{\partial \gamma_{\lambda c}} = (E_\lambda - E)^{-1}\left(e_c \gamma_\lambda^T + \gamma_\lambda e_c^T\right).
```

The derivative of the resolvent ``W_s = (I - R_s L_0)^{-1}`` is
``\partial W_s = W_s (\partial R_s) L_0 W_s``. It reuses the LU factor of
``(I - R_s L_0)`` from the primal evaluation.

## Background smoothness penalty

The penalty uses the singular values of
``J_{\mathrm{bg}}(E_k) = M_{\mathrm{bg}}(E_k)^{-1}\, dM_{\mathrm{bg}}(E_k)/dE``.
Plain second derivatives of `eigvalsh` give `NaN` when singular values repeat, for
example at ``R_0 = 0``. `Resonax.jl` therefore uses:

- the Daleckii-Krein divided-difference rule: a custom `ForwardDiff.Dual` method in
  the generic model, and analytic first and second derivatives in the optimizer
  (`src/optimize/SmoothnessDerivatives.jl`);
- a ``C^2`` log-wall, ``-\log u + u - 1 - \tfrac{1}{2}(u - 1)^2``.

## Analytic resolution fold

The fold convolves the model with the experimental resolution by contour integrals.
Pole search and circle placement run outside AD. A small shift of a contour does not
change a Cauchy integral, so the fold is a fixed linear map for the derivatives.
`FoldDiagnostics` reports the pole count and the remainder tail at each point, so the
user can check the fold.
