# Project guidance

## Purpose and layout

- `Resonax.jl` is a native Julia package for differentiable R-matrix analysis of
  nuclear cross sections.
- `src/` holds production code. `src/Resonax.jl` and its exports define the public
  API. Keep the API small.
- `src/spec/` is eager setup code (`Arblib.jl`, `WignerSymbols.jl`). It runs once
  when a problem is compiled.
- `src/model/` is the generic forward model. It must accept any `T <: Number`, so
  that `ForwardDiff.Dual`, `Double64` and `Float64` all work. Do not call `Arblib`,
  LAPACK `eigen` or other `Float64`-only code on the differentiated path.
- `docs/src/design/` describes the design. Read the relevant page before you change
  a component. If the design changes, update the page in the same pull request.
- `test/identities/` holds physics identity tests. `test/oracle/` holds the AZURE2
  gates. `test/fixtures/` holds the committed reference data.
- `containers/` and `tools/azure2/` regenerate AZURE2 fixtures. Tests never run
  AZURE2. Regenerate fixtures only on purpose.

## Code style

- Follow the [SciML style guide](https://docs.sciml.ai/SciMLStyle/stable/). Its
  rules on names, generic code and APIs also apply.
- Use Greek letters for internal maths names where they match the design docs and
  the literature: `ρ`, `η`, `ω`, `γ`. Keep ASCII for exported names, keyword
  arguments, struct fields and JSON keys, so that no user must type Unicode.
  Names with a unit suffix stay ASCII (`theta_deg`, `sigma_mev`).
- Runic.jl sets the format. CI rejects unformatted code. Before each commit, run:

  ```bash
  julia --project=@runic -e 'using Runic; exit(Runic.main(ARGS))' -- --inplace .
  ```

  If Runic is not installed, run
  `julia --project=@runic -e 'using Pkg; Pkg.add("Runic")'` first.

## Tests

Run the tests with this exact command, so that the output is easy to read:

```bash
CI=true julia --project=. --color=no -e 'using Pkg; Pkg.test()' 2>&1 | cat
```

- Run the tests before each commit.
- New behaviour needs focused unit tests. Include boundary and regression inputs.
- Compare floating-point results with explicit tolerances (`isapprox` with `rtol`
  or `atol`). Write down why each tolerance has its value.
- Accuracy and speed both matter. A change can trade some accuracy for speed if
  the results stay well inside the uncertainties of the data and the physics.
- If you loosen a tolerance, give the old and new values, the reason and the
  measured speed-up in the commit message. Never loosen a tolerance only to make
  a failing test pass.
- A change to numerical code must keep the identity tests and the AZURE2 gates
  passing. Read them before you change numerical code.

## Work tracking

- Track all work in GitHub Issues (`sam-bailey/Resonax.jl`), not in files in the
  repository. The repository does not use Discussions.
- Use labels to sort issues:
  - `roadmap`: the gated phases. Do not start a phase until the gate of the
    previous phase passes.
  - `design`: an open design question. When the question is settled, record the
    decision in `docs/src/design/` and close the issue from that pull request.
  - `bug`, `enhancement`, `documentation`: other work.
- Link each pull request to the issue that it closes.
- Record user-visible changes in `CHANGELOG.md`. Releases mark the versions.

## Writing

Write prose in ASD-STE100 Simplified Technical English: docs, docstrings, comments,
commit messages and reports to the user.

- Use short sentences, the active voice and the imperative for instructions.
- Use one word for one meaning.
- Give the result first, then the evidence, then the limits.
- Give each number with its unit and, where it matters, its tolerance.

## Git and GitHub

- `origin` uses the exe.dev GitHub integration. Use `gh` with
  `GH_HOST=github.int.exe.xyz`.
- Never commit to or push to `main`. Do each unit of work on its own branch.
- Make each commit one unit of work with its own tests. Write short commit subjects
  in the imperative.
- Open a draft pull request early with `gh pr create --draft`. Mark it ready with
  `gh pr ready` when the tests pass.
- CI runs on pull requests that are not drafts, on merges to `main` and on `v*`
  tags. It does not run on a push to a branch.
- The docs workflow publishes a preview of each ready pull request at
  `https://sam-bailey.github.io/Resonax.jl/previews/PR<n>/` and comments the link
  on the pull request. The preview is deleted when the pull request closes. A merge
  to `main` publishes `dev/`.
- To get changes from `main`, merge `main` into the branch. Do not rebase a pushed
  branch.
- Never merge a pull request. A human reviews and merges each one.
- Never commit secrets, `Manifest.toml` or `docs/build/`.
- Ask before destructive operations or broad changes to package semantics.
