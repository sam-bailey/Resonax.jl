# Provenance

`test.in` and `test-coulcc.out` are vendored, unmodified, from
[floresab/coulcc-25](https://github.com/floresab/coulcc-25) at commit
`5eb16cab19cc47ad7441e9dd018e3135fd396faa` (2026-04-26) — a modern-Fortran
refactor of the original `COULCC` (A. R. Barnett and I. J. Thompson,
*A continued-fraction algorithm for Coulomb functions of complex order with
complex arguments*, Comput. Phys. Commun. **36** (1985) 363), verified by
that repository's author to reproduce the original CPC test output.

These are the algorithm's own certification test cases — not ones we wrote —
covering both ordinary and stressed regimes (WKB-large-argument, near-pole,
overflow, and non-convergence cases such as `'NO CF1 CONVERGENCE'`).

**Why this fixture exists, and why there's no vendored Fortran or compiled
extension:** the design (`docs/design.md` §4; formerly `design_doc.md` §4.2) calls for tabulating Coulomb functions from
"a trusted double-precision CPU implementation" of COULCC or COULFG, and
explicitly rules out GSL (its WKB switch in ~0.3–3 MeV is discontinuous,
disqualifying for gradient-based work). We evaluated compiling COULCC
ourselves via f2py, but `mpmath.coulombf`/`coulombg` (with `mpmath.diff` for
the derivatives) reproduce this fixture's values exactly and are already a
pure-Python, actively maintained dependency — no Fortran compiler, no
meson-python migration, nothing platform-specific. `spec/coulomb_grid.py`
uses `mpmath` as the actual generator; this fixture exists purely to prove
that choice is trustworthy, per `docs/design.md` §5 ("prefer identities to
end-to-end tests") applied to a dependency swap rather than to our own code.

`tests/oracle/test_coulomb_reference.py` parses `test-coulcc.out` and checks
`mpmath` against every plain (non-Whittaker-transformed) Coulomb case in it.
