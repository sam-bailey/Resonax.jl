"""
    FitResult

The result of [`fit`](@ref).

Fields:

- `x`: the free parameters at the end point.
- `chi2`: chi-squared at `x`.
- `objective`: the fit objective at `x` (chi-squared, Brune barrier and smoothness
  penalty, with the weights of the last stage).
- `dof`: the degrees of freedom.
- `converged`: `true` when the stop rule ended the fit.
- `message`: why the fit ended.
- `iterations`: the number of trial steps.
- `evaluations`: the number of value-and-gradient evaluations.
- `hessians`: the number of exact Hessians.
- `seconds`: the wall time of the fit.
- `at_bound`: the names of the parameters at a bound at `x`.
- `fold_ok`: `true` when each analytic fold group passes `fold_diagnostics` at `x`.
- `history`: the objective after each accepted step.
"""
struct FitResult
    x::Vector{Float64}
    chi2::Float64
    objective::Float64
    dof::Int
    converged::Bool
    message::String
    iterations::Int
    evaluations::Int
    hessians::Int
    seconds::Float64
    at_bound::Vector{String}
    fold_ok::Bool
    history::Vector{Float64}
end

"""Return `chi2 / dof` of `r`, or `NaN` when `dof == 0`."""
reduced_chi2(r::FitResult) = r.dof > 0 ? r.chi2 / r.dof : NaN

function Base.show(io::IO, ::MIME"text/plain", r::FitResult)
    println(io, "FitResult: chi2 = ", round(r.chi2; digits = 3), " (reduced chi2 = ", round(reduced_chi2(r); sigdigits = 4), ")")
    println(io, "  ", r.converged ? "converged" : "not converged", ": ", r.message)
    println(io, "  ", r.iterations, " iterations, ", r.evaluations, " evaluations, ", r.hessians, " Hessians, ", round(r.seconds; sigdigits = 3), " s")
    isempty(r.at_bound) || println(io, "  at a bound: ", join(r.at_bound, ", "))
    return print(io, "  analytic fold diagnostics: ", r.fold_ok ? "ok" : "NOT ok")
end

# The Brune barrier and smoothness weights of the continuation stages. The first
# stage holds the levels and the background firmly while the poles settle. The last
# stage gives the fit objective.
const _BRUNE_WEIGHTS = (1.0, 0.1)
const _SMOOTHNESS_WEIGHTS = (500.0, 50.0)

function _stage_schedule(p::Problem)
    has_brune = _has_variable_brune_edge(p.spec)
    has_smooth = !isempty(p.smoothness_specs)
    has_brune || has_smooth || return [(0.0, 0.0)]
    bw = has_brune ? _BRUNE_WEIGHTS : (0.0, 0.0)
    sw = has_smooth ? _SMOOTHNESS_WEIGHTS : (0.0, 0.0)
    return [(bw[1], sw[1]), (bw[2], sw[2])]
end

"""
    fit(p::Problem; x0=p.x0, chi2_tol=0.01, max_iterations=3000, refresh_every=10,
        verbose=false) -> FitResult

Fit the free parameters of `p` from `x0` inside the bounds of `p`. Each stage runs
BFGS with a strong-Wolfe line search. The last stage then ends with a periodic
Saddle-Free Trust-Region Newton method, which checks the stop rule with exact
Hessians. An active set holds the parameters at their bounds (see the design page
"Optimizer").

The fit minimizes chi-squared plus the Brune barrier and the smoothness penalty. It
runs in stages: the first stage uses larger penalty weights, the last stage the final
weights. Each stage can use half of the iterations that are left. A stage stops when
the decrease that the model expects is less than `chi2_tol * max(1, chi2 / dof)` (a
stage that is not the last one uses `max(chi2_tol, 1)`), or after `max_iterations`
iterations in total. `refresh_every` sets the number of trust-region steps between
exact Hessians.
"""
function fit(
        p::Problem; x0::AbstractVector{<:Real} = p.x0, chi2_tol::Real = 0.01, max_iterations::Integer = 3000,
        refresh_every::Integer = 10, verbose::Bool = false,
    )
    _require_values(p)
    n = n_free(p)
    length(x0) == n || throw(ArgumentError("x0 has $(length(x0)) entries; the problem has $(n) free parameters"))
    chi2_tol > 0 || throw(ArgumentError("chi2_tol must be positive"))
    t_start = time()
    ws = _DerivWorkspace(p)
    scale = p.scale
    lo, hi = p.lower ./ scale, p.upper ./ scale
    u = clamp.(Vector{Float64}(x0) ./ scale, lo, hi)
    counts = (iterations = Ref(0), evaluations = Ref(0), hessians = Ref(0))
    history = Float64[]
    stages = _stage_schedule(p)
    converged = false
    message = "iteration limit reached"
    f = NaN
    qn = (W = zeros(0, 0), walk = Int[])
    for (k, (bw, sw)) in enumerate(stages)
        last_stage = k == length(stages)
        # As in the prototype, each stage can use half of the iterations that are left.
        used = counts.iterations[]
        budget = used + (max_iterations - used) ÷ (length(stages) - k + 1)
        # A stage that is not the last one only prepares the start point.
        tol_factor = last_stage ? Float64(chi2_tol) : max(Float64(chi2_tol), 1.0)
        weights = (brune_weight = bw, smoothness_weight = sw)
        u, f, qn, converged, message = _bfgs_stage(
            ws, u, lo, hi, scale, qn; weights..., tol_factor = tol_factor, budget = budget, counts = counts,
            history = history, verbose = verbose, stage = k,
        )
        isfinite(f) || break
        # The trust-region phase checks the stop rule with an exact Hessian and ends
        # the fit with Newton steps.
        if last_stage && counts.iterations[] < max_iterations
            u, f, converged, message = _fit_stage(
                ws, u, lo, hi, scale; weights..., tol_factor = tol_factor, budget = max_iterations,
                refresh_every = refresh_every, counts = counts, history = history, verbose = verbose, stage = k,
            )
        end
    end
    x = u .* scale
    r = _sector_derivatives!(ws, x; brune_weight = stages[end][1], smoothness_weight = stages[end][2], gradient = false, hessian = false)
    at_bound = [p.names[i] for i in 1:n if lo[i] < hi[i] && (u[i] <= lo[i] || u[i] >= hi[i])]
    # The pole search needs a point in the valid domain.
    fold_ok = r.valid && all(d -> d.ok, fold_diagnostics(p, x))
    return FitResult(
        x, r.chi2, r.value, dof(p), converged, message, counts.iterations[], counts.evaluations[],
        counts.hessians[], time() - t_start, at_bound, fold_ok, history,
    )
end

# The objective, its gradient and (on request) its Hessian at the scaled point `u`.
# Outside the valid domain the value is `Inf`.
function _scaled_evaluate(ws::_DerivWorkspace, u::Vector{Float64}, scale::Vector{Float64}, counts; hessian::Bool, weights...)
    hessian ? (counts.hessians[] += 1) : (counts.evaluations[] += 1)
    r = _sector_derivatives!(ws, u .* scale; weights..., hessian = hessian)
    r.valid || return (value = Inf, chi2 = NaN, g = Float64[], H = nothing)
    g = r.gradient .* scale
    H = hessian ? r.hessian .* scale .* transpose(scale) : nothing
    return (value = r.value, chi2 = r.chi2, g = g, H = H)
end

# The quasi-Newton phase of one stage: BFGS with a strong-Wolfe line search on the
# walk set, in scaled coordinates. `qn` carries the inverse Hessian model `W` and its
# walk set from the previous stage; an empty `W` starts from the identity. Return the
# end point, its objective, the model, whether the stop rule ended the phase and why
# the phase ended.
function _bfgs_stage(
        ws::_DerivWorkspace, u::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64}, scale::Vector{Float64}, qn;
        brune_weight, smoothness_weight, tol_factor, budget, counts, history, verbose, stage,
    )
    p = ws.problem
    weights = (brune_weight = brune_weight, smoothness_weight = smoothness_weight)
    n_dof = max(dof(p), 1)
    evaluate(u_eval) = _scaled_evaluate(ws, u_eval, scale, counts; hessian = false, weights...)

    e = evaluate(u)
    isfinite(e.value) || return u, Inf, qn, false, "the start point is outside the valid domain"
    f, chi2_value, g = e.value, e.chi2, e.g
    held = _outward(u, g, lo, hi)
    walk = findall(!, held)
    W, fresh = if isempty(qn.W)
        Matrix{Float64}(I, length(walk), length(walk)), true
    else
        _move_inverse(qn.W, qn.walk, walk), false
    end
    # SciPy's rule for the first step: the line search starts where a linear model
    # expects the decrease ‖g‖/2.
    f_old = f + norm(g[walk]) / 2

    while true
        isempty(walk) && return u, f, (W = W, walk = walk), true, "every free parameter is at a bound"
        g_w = g[walk]
        tol = tol_factor * max(1.0, chi2_value / n_dof)
        0.5 * dot(g_w, W * g_w) < tol && return u, f, (W = W, walk = walk), true, "expected decrease below chi2_tol"
        counts.iterations[] >= budget && return u, f, (W = W, walk = walk), false, "iteration limit reached"
        d = -(W * g_w)
        if dot(g_w, d) >= 0
            W, fresh = Matrix{Float64}(I, length(walk), length(walk)), true
            d = -g_w
        end
        slope0 = dot(g_w, d)
        α1 = 2.02 * (f - f_old) / slope0
        α1 = isfinite(α1) && α1 > 0 ? min(1.0, α1) : 1.0
        counts.iterations[] += 1
        function φ(α)
            u_t = copy(u)
            u_t[walk] .= clamp.(u[walk] .+ α .* d, lo[walk], hi[walk])
            e_t = evaluate(u_t)
            isfinite(e_t.value) || return Inf, NaN, nothing
            return e_t.value, dot(e_t.g[walk], d), (u_t, e_t)
        end
        ls = _wolfe_search(φ, f, slope0, α1)
        if ls === nothing
            fresh && return u, f, (W = W, walk = walk), false, "the line search failed"
            # Start BFGS again from the identity.
            W, fresh = Matrix{Float64}(I, length(walk), length(walk)), true
            f_old = f + norm(g_w) / 2
            verbose && @info "stage $(stage) iteration $(counts.iterations[]): line search failed, BFGS starts again"
            continue
        end
        α, f_new, (u_t, e_t) = ls
        s = u_t[walk] .- u[walk]
        y = e_t.g[walk] .- g_w
        _bfgs_inverse_update!(W, s, y) && (fresh = false)
        f_old = f
        u, f, chi2_value, g = u_t, f_new, e_t.chi2, e_t.g
        push!(history, f)
        verbose && @info "stage $(stage) iteration $(counts.iterations[])" objective = f α step = norm(s) walk = length(walk)
        # Hold the parameters that reached a bound and release those that point back
        # into the box.
        new_held = (held .& .!_inward(held, u, g, lo, hi)) .| _outward(u, g, lo, hi)
        if new_held != held
            new_walk = findall(!, new_held)
            W = _move_inverse(W, walk, new_walk)
            held, walk = new_held, new_walk
        end
    end
    return
end

# The inverse Hessian model `W` of the walk set `old_walk` moved to `new_walk`. A
# parameter that leaves the walk set is removed with the Schur downdate; a parameter
# that joins it starts uncoupled with unit curvature, as in the first model `W = I`.
function _move_inverse(W::Matrix{Float64}, old_walk::Vector{Int}, new_walk::Vector{Int})
    old_walk == new_walk && return W
    keep = BitVector(j in new_walk for j in old_walk)
    W_kept = _downdate_inverse(W, keep)
    return _embed(W_kept, old_walk[keep], new_walk, ones(maximum(new_walk; init = 0)))
end

# One stage of the fit: the trust-region iteration with fixed penalty weights.
# Return the end point, its objective, whether the stop rule ended the stage and why
# the stage ended.
function _fit_stage(
        ws::_DerivWorkspace, u::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64}, scale::Vector{Float64};
        brune_weight, smoothness_weight, kwargs...,
    )
    weights = (brune_weight = brune_weight, smoothness_weight = smoothness_weight)
    counts = kwargs[:counts]
    evaluate(u_eval; hessian) = _scaled_evaluate(ws, u_eval, scale, counts; hessian = hessian, weights...)
    return _tr_stage(evaluate, u, lo, hi, max(dof(ws.problem), 1); kwargs...)
end

# The trust-region iteration on the objective `evaluate(u; hessian)`, which returns
# `(value, chi2, g, H)` at the scaled point `u`. `n_dof` scales the stop tolerance.
function _tr_stage(
        evaluate, u::Vector{Float64}, lo::Vector{Float64}, hi::Vector{Float64}, n_dof::Integer;
        tol_factor, budget, refresh_every, counts, history, verbose, stage,
    )
    e = evaluate(u; hessian = true)
    isfinite(e.value) || return u, Inf, false, "the start point is outside the valid domain"
    f, chi2_value, g, H_full = e.value, e.chi2, e.g, e.H
    held = _outward(u, g, lo, hi)
    walk = findall(!, held)
    curv(H) = max.(abs.(diag(H)), 1.0e-5)
    d_full = curv(H_full)
    m = _TRModel(H_full[walk, walk])
    Δ = Inf
    age = 0
    rejected = 0
    Δ_max = 1.0e3 * sqrt(max(length(u), 1))
    # The parameters that the box stopped at the current point. A model step can push
    # a parameter out of the box although its gradient points into the box, because
    # the step couples it to the other parameters. The stop rule must not release such
    # a parameter again before the point moves: the stage then holds and releases it
    # without end, and computes a Hessian each time.
    blocked = falses(length(u))

    function refresh!()
        e_h = evaluate(u; hessian = true)
        H_full = e_h.H
        d_full = curv(H_full)
        m = _TRModel(H_full[walk, walk])
        age = 0
        rejected = 0
        return nothing
    end

    while true
        tol = tol_factor * max(1.0, chi2_value / n_dof)
        if isempty(walk)
            return u, f, true, "every free parameter is at a bound"
        end
        g_w = g[walk]
        # Stop rule. A BFGS model can be wrong, so check the gain again with an exact
        # Hessian before the stage ends.
        if _expected_gain(m, g_w) < tol
            if !m.exact
                refresh!()
                continue
            end
            release = _inward(held, u, g, lo, hi) .& .!blocked
            any(release) || return u, f, true, "expected decrease below chi2_tol"
            old = walk
            held .&= .!release
            walk = findall(!, held)
            _start_bfgs!(m)
            m.B, m.W = _add_to_model(m.B, m.W, old, walk, d_full)
            continue
        end
        counts.iterations[] >= budget && return u, f, false, "iteration limit reached"
        # The full step of the model sets the first trust radius.
        if !isfinite(Δ)
            Δ = min(norm(_tr_step!(m, g_w, Inf)), Δ_max)
        end
        pw = _tr_step!(m, g_w, Δ)
        a = dot(g_w, pw)
        b = _curvature(m, pw)
        t, hit = _box_step(u[walk], pw, lo[walk], hi[walk])
        if t <= 1.0e-12
            # The step leaves the box at once: hold the parameters that block it.
            any(hit) || return u, f, false, "no feasible step"
            _hold!(held, walk, hit)
            _hold!(blocked, walk, hit)
            _start_bfgs!(m)
            m.B, m.W = _remove_from_model(m.B, m.W, .!hit)
            walk = findall(!, held)
            continue
        end
        step = t .* pw
        pred = -(t * a + 0.5 * t^2 * b)
        u_t = copy(u)
        u_t[walk] .= clamp.(u[walk] .+ step, lo[walk], hi[walk])
        for (j, i) in enumerate(walk)
            hit[j] && (u_t[i] = pw[j] > 0 ? hi[i] : lo[i])
        end
        counts.iterations[] += 1
        e_t = evaluate(u_t; hessian = false)
        ρ = isfinite(e_t.value) ? (f - e_t.value) / pred : -Inf
        step_norm = norm(step)
        verbose && @info "stage $(stage) iteration $(counts.iterations[])" objective = f trial = e_t.value ρ Δ step_norm exact = m.exact walk = length(walk)
        if !isfinite(e_t.value)
            # Outside the valid domain: reject and shrink.
            Δ = 0.25 * min(Δ, step_norm)
        elseif ρ < 0.25
            Δ = 0.25 * step_norm
        elseif ρ > 0.75 && step_norm >= 0.99 * Δ
            Δ = min(2 * Δ, Δ_max)
        end
        if isfinite(e_t.value) && e_t.value < f && ρ > 1.0e-4
            s = u_t[walk] .- u[walk]
            y = e_t.g[walk] .- g_w
            u, f, chi2_value, g = u_t, e_t.value, e_t.chi2, e_t.g
            fill!(blocked, false)
            push!(history, f)
            _bfgs_update!(m, s, y)
            age += 1
            # Hold the parameters that reached a bound and release those that point
            # back into the box.
            new_held = (held .& .!_inward(held, u, g, lo, hi)) .| _outward(u, g, lo, hi)
            if new_held != held
                old = walk
                keep = .!new_held[old]
                _start_bfgs!(m)
                m.B, m.W = _remove_from_model(m.B, m.W, keep)
                kept = old[keep]
                held = new_held
                walk = findall(!, held)
                m.B, m.W = _add_to_model(m.B, m.W, kept, walk, d_full)
            end
            rejected = 0
            age >= refresh_every && refresh!()
        else
            # A rejected step. Its gradient still measures the curvature along the
            # step, so it updates the BFGS model. Two rejected BFGS steps in a row
            # show that the model is poor here: refresh the Hessian.
            if isfinite(e_t.value)
                _bfgs_update!(m, u_t[walk] .- u[walk], e_t.g[walk] .- g_w)
            end
            rejected += 1
            rejected >= 2 && refresh!()
        end
    end
    return
end

function _hold!(held::BitVector, walk::Vector{Int}, hit::AbstractVector{Bool})
    for (j, i) in enumerate(walk)
        hit[j] && (held[i] = true)
    end
    return held
end
