# The quadratic model and the steps of the periodic Saddle-Free Trust-Region Newton
# method with damped BFGS (see docs/src/design/optimizer.md, "Local solver"). All
# vectors and matrices are on the walk set, in scaled coordinates.

# The model of the objective on the walk set. Right after a Hessian refresh the model
# is "exact": it uses the eigenpairs of the Hessian, B = Q |Λ|_ε Qᵀ. After the first
# accepted step it becomes a BFGS model with the Hessian approximation B and its
# inverse W.
mutable struct _TRModel
    exact::Bool
    Q::Matrix{Float64}
    d::Vector{Float64}     # |Λ|_ε
    λ_min::Float64
    μ::Float64             # the shift of the last exact step
    B::Matrix{Float64}
    W::Matrix{Float64}
end

# The saddle-free model of the walk Hessian `H`: |λ_i| with the floor
# ε = 1e-10 max(max|λ|, 1). The floor is above the error of the Hessian (about 1e-13
# relative), and it is small: the trust radius, not ε, limits the step along flat
# directions. A larger floor makes flat directions look stiff, and the stop rule then
# ends the fit too early.
function _TRModel(H::AbstractMatrix{Float64})
    n = size(H, 1)
    n == 0 && return _TRModel(true, zeros(0, 0), Float64[], 0.0, 0.0, zeros(0, 0), zeros(0, 0))
    E = eigen(Symmetric(H))
    λ_abs_max = maximum(abs, E.values)
    ε = 1.0e-10 * max(λ_abs_max, 1.0)
    d = max.(abs.(E.values), ε)
    return _TRModel(true, E.vectors, d, first(E.values), 0.0, zeros(0, 0), zeros(0, 0))
end

# Turn an exact model into a BFGS model with B₀ = Q |Λ|_ε Qᵀ. The trust radius limits
# the step, so B₀ does not include the shift μ. With μ in B₀, the model underestimates
# the remaining decrease after a short step, and the stop rule asks for Hessians that
# it does not need.
function _start_bfgs!(m::_TRModel)
    m.exact || return m
    Q, d = m.Q, m.d
    m.B = _symmetrize!(Q * (d .* transpose(Q)))
    m.W = _symmetrize!(Q * (transpose(Q) ./ d))
    m.exact = false
    return m
end

# pᵀ B p of the model.
function _curvature(m::_TRModel, p::AbstractVector)
    if m.exact
        c = transpose(m.Q) * p
        return sum(m.d .* c .^ 2)
    end
    return dot(p, m.B * p)
end

# The decrease that the model expects from a full step to its minimum:
# ½ gᵀ (|H| + μ I)⁻¹ g, with μ = 0 for the exact model.
function _expected_gain(m::_TRModel, g::AbstractVector)
    isempty(g) && return 0.0
    if m.exact
        c = transpose(m.Q) * g
        return 0.5 * sum(c .^ 2 ./ m.d)
    end
    return 0.5 * dot(g, m.W * g)
end

# The trust-region step of the exact model: p(μ) = -Q (|Λ|_ε + μ I)⁻¹ Qᵀ g with the
# smallest μ >= 0 such that ‖p(μ)‖ <= Δ. Newton's method on 1/‖p(μ)‖ - 1/Δ converges
# from μ = 0 without overshoot, because that function is concave in μ.
function _exact_step!(m::_TRModel, g::AbstractVector, Δ::Float64)
    c = transpose(m.Q) * g
    pnorm(μ) = sqrt(sum((c ./ (m.d .+ μ)) .^ 2))
    μ = 0.0
    if pnorm(0.0) > Δ
        for _ in 1:100
            q = c ./ (m.d .+ μ)
            pn = sqrt(sum(q .^ 2))
            abs(pn - Δ) <= 1.0e-6 * Δ && break
            dpn = -sum(q .^ 2 ./ (m.d .+ μ)) / pn          # d‖p‖/dμ
            μ = max(μ - (1 / pn - 1 / Δ) / (-dpn / pn^2), 0.0)
        end
    end
    m.μ = μ
    return -(m.Q * (c ./ (m.d .+ μ)))
end

# The dogleg step of the BFGS model inside ‖p‖ <= Δ.
function _dogleg_step(m::_TRModel, g::AbstractVector, Δ::Float64)
    p_n = -(m.W * g)
    norm(p_n) <= Δ && return p_n
    gBg = dot(g, m.B * g)
    g_norm = norm(g)
    p_c = -(g_norm^2 / gBg) * g
    norm(p_c) >= Δ && return -(Δ / g_norm) * g
    # The point on the segment from p_c to p_n with ‖p‖ = Δ.
    v = p_n - p_c
    a, b, cc = dot(v, v), 2 * dot(p_c, v), dot(p_c, p_c) - Δ^2
    τ = (-b + sqrt(b^2 - 4a * cc)) / (2a)
    return p_c + τ * v
end

_tr_step!(m::_TRModel, g::AbstractVector, Δ::Float64) = m.exact ? _exact_step!(m, g, Δ) : _dogleg_step(m, g, Δ)

# The damped BFGS update of B and W for the step s and the gradient change y. Powell
# damping keeps sᵀỹ >= 0.2 sᵀBs. If ỹᵀWỹ / sᵀỹ > 5, the step saw much more curvature
# than the model, for example a short step that stopped at a bound. The update is then
# skipped. Return whether the model changed.
function _bfgs_update!(m::_TRModel, s::AbstractVector, y::AbstractVector)
    _start_bfgs!(m)
    Bs = m.B * s
    sBs = dot(s, Bs)
    sBs > 0 || return false
    sy = dot(s, y)
    θ = sy >= 0.2 * sBs ? 1.0 : 0.8 * sBs / (sBs - sy)
    ỹ = θ .* y .+ (1 - θ) .* Bs
    sỹ = dot(s, ỹ)
    sỹ > 0 || return false
    Wỹ = m.W * ỹ
    ỹWỹ = dot(ỹ, Wỹ)
    ỹWỹ / sỹ <= 5 || return false
    ρ = 1 / sỹ
    # Inverse update W⁺ = (I - ρ s ỹᵀ) W (I - ρ ỹ sᵀ) + ρ s sᵀ.
    BLAS.ger!(ρ * (1 + ρ * ỹWỹ), s, s, m.W)
    BLAS.ger!(-ρ, s, Wỹ, m.W)
    BLAS.ger!(-ρ, Wỹ, s, m.W)
    # Direct update B⁺ = B - Bs sᵀB / sᵀBs + ỹ ỹᵀ / sᵀỹ.
    BLAS.ger!(-1 / sBs, Bs, Bs, m.B)
    BLAS.ger!(ρ, ỹ, ỹ, m.B)
    _symmetrize!(m.W)
    _symmetrize!(m.B)
    return true
end
