# The line search and the inverse BFGS update of the quasi-Newton phase of the local
# solver (see docs/src/design/optimizer.md, "Local solver").

# A strong-Wolfe line search (Nocedal and Wright, Algorithms 3.5 and 3.6). `φ(α)`
# returns `(value, slope, data)`: the objective at step length `α`, its derivative
# along the search direction and any data that the caller wants back. A point outside
# the valid domain has `value = Inf`; the search then takes a shorter step. `f0` and
# `slope0 < 0` are the value and the slope at `α = 0`, and `α1` is the first trial
# step. Return `(α, value, data)` for a step that satisfies
#
#     φ(α) <= f0 + c1 α slope0   and   |φ'(α)| <= c2 |slope0|,
#
# or `nothing` when no such step is found within `max_evals` evaluations.
function _wolfe_search(
        φ, f0::Float64, slope0::Float64, α1::Float64;
        c1::Float64 = 1.0e-4, c2::Float64 = 0.9, α_max::Float64 = 1.0e3, max_evals::Int = 30,
    )
    slope0 < 0 || return nothing
    n_evals = 0
    α_prev, f_prev, slope_prev = 0.0, f0, slope0
    α = min(α1, α_max)
    while n_evals < max_evals
        f, slope, data = φ(α)
        n_evals += 1
        if !isfinite(f) || f > f0 + c1 * α * slope0 || (n_evals > 1 && f >= f_prev)
            return _wolfe_zoom(φ, f0, slope0, α_prev, f_prev, slope_prev, α, f, c1, c2, max_evals - n_evals)
        end
        abs(slope) <= -c2 * slope0 && return (α, f, data)
        if slope >= 0
            return _wolfe_zoom(φ, f0, slope0, α, f, slope, α_prev, f_prev, c1, c2, max_evals - n_evals)
        end
        α_prev, f_prev, slope_prev = α, f, slope
        α >= α_max && return nothing
        α = min(2 * α, α_max)
    end
    return nothing
end

# The zoom phase: `α_lo` satisfies the sufficient decrease and has the lowest value so
# far, and the interval between `α_lo` and `α_hi` contains a strong-Wolfe step. Each
# trial step minimizes the quadratic through `f_lo`, `slope_lo` and `f_hi`, kept at
# least a tenth of the interval away from its ends; it bisects when `f_hi` is not
# finite.
function _wolfe_zoom(φ, f0, slope0, α_lo, f_lo, slope_lo, α_hi, f_hi, c1, c2, max_evals)
    for _ in 1:max_evals
        width = α_hi - α_lo
        abs(width) <= 1.0e-12 * max(abs(α_lo), abs(α_hi)) && return nothing
        α = α_lo + width / 2
        if isfinite(f_hi)
            denom = f_hi - f_lo - slope_lo * width
            if denom > 0
                q = α_lo - slope_lo * width^2 / (2 * denom)
                a, b = minmax(α_lo + 0.1 * width, α_hi - 0.1 * width)
                α = clamp(q, a, b)
            end
        end
        f, slope, data = φ(α)
        if !isfinite(f) || f > f0 + c1 * α * slope0 || f >= f_lo
            α_hi, f_hi = α, f
        else
            abs(slope) <= -c2 * slope0 && return (α, f, data)
            slope * (α_hi - α_lo) >= 0 && ((α_hi, f_hi) = (α_lo, f_lo))
            α_lo, f_lo, slope_lo = α, f, slope
        end
    end
    return nothing
end

# The inverse BFGS update W⁺ = (I - ρ s yᵀ) W (I - ρ y sᵀ) + ρ s sᵀ with ρ = 1 / sᵀy.
# Skip the update when sᵀy is not positive enough, which keeps W positive definite.
# Return whether W changed.
function _bfgs_inverse_update!(W::Matrix{Float64}, s::AbstractVector, y::AbstractVector)
    sy = dot(s, y)
    sy > 1.0e-10 * norm(s) * norm(y) || return false
    ρ = 1 / sy
    Wy = W * y
    BLAS.ger!(ρ * (1 + ρ * dot(y, Wy)), s, s, W)
    BLAS.ger!(-ρ, s, Wy, W)
    BLAS.ger!(-ρ, Wy, s, W)
    _symmetrize!(W)
    return true
end
