# Bounds for the local solver. The solver works in scaled coordinates
# u = x ./ scale. A parameter is "held" when it is at a bound and the gradient points
# out of the box; the solver then moves only the other parameters, the "walk" set.

# The parameters at a bound with the gradient pointing out of the box. A parameter
# with lower == upper is always held.
function _outward(u::AbstractVector, g::AbstractVector, lo::AbstractVector, hi::AbstractVector)
    return BitVector(
        lo[i] >= hi[i] || (u[i] <= lo[i] && g[i] > 0) || (u[i] >= hi[i] && g[i] < 0)
            for i in eachindex(u)
    )
end

# The held parameters whose gradient now points into the box.
function _inward(held::BitVector, u::AbstractVector, g::AbstractVector, lo::AbstractVector, hi::AbstractVector)
    return BitVector(
        held[i] && lo[i] < hi[i] && ((u[i] <= lo[i] && g[i] < 0) || (u[i] >= hi[i] && g[i] > 0))
            for i in eachindex(u)
    )
end

# The largest t in [0, 1] such that u + t p stays in the box, and the parameters
# that reach a bound at that t.
function _box_step(u_w::AbstractVector, p::AbstractVector, lo_w::AbstractVector, hi_w::AbstractVector)
    t = 1.0
    for i in eachindex(p)
        if p[i] > 0 && isfinite(hi_w[i])
            t = min(t, max(0.0, (hi_w[i] - u_w[i]) / p[i]))
        elseif p[i] < 0 && isfinite(lo_w[i])
            t = min(t, max(0.0, (lo_w[i] - u_w[i]) / p[i]))
        end
    end
    hit = falses(length(p))
    t < 1.0 || return t, hit
    for i in eachindex(p)
        if p[i] > 0 && isfinite(hi_w[i])
            hit[i] = (hi_w[i] - u_w[i]) <= t * p[i] * (1 + 1.0e-12)
        elseif p[i] < 0 && isfinite(lo_w[i])
            hit[i] = (lo_w[i] - u_w[i]) >= t * p[i] * (1 + 1.0e-12)
        end
    end
    return t, hit
end

# The model of the walk set after `keep` (a mask on the old walk set) is kept. The
# Hessian model B loses the rows and columns of the removed parameters. Its inverse W
# gets the Schur downdate W_FF - W_FA W_AA⁻¹ W_AF, which is the inverse of B_FF.
function _remove_from_model(B::Matrix{Float64}, W::Matrix{Float64}, keep::AbstractVector{Bool})
    F = findall(keep)
    A = findall(!, keep)
    isempty(A) && return B, W
    B_new = B[F, F]
    W_new = W[F, F]
    if !isempty(F)
        W_AA = Symmetric(W[A, A])
        W_FA = W[F, A]
        W_new .-= W_FA * (cholesky(W_AA; check = false) \ transpose(W_FA))
        _symmetrize!(W_new)
    end
    return B_new, W_new
end

# The model after the parameters `added` join the walk set. Their curvature is
# `d[i] = max(|H_ii|, ε)` from the last exact Hessian, and they start uncoupled.
function _add_to_model(
        B::Matrix{Float64}, W::Matrix{Float64}, old_walk::Vector{Int}, new_walk::Vector{Int}, d::Vector{Float64}
    )
    pos = Dict(j => k for (k, j) in enumerate(old_walk))
    n = length(new_walk)
    B_new = zeros(n, n)
    W_new = zeros(n, n)
    for (a, ja) in enumerate(new_walk), (b, jb) in enumerate(new_walk)
        ka, kb = get(pos, ja, 0), get(pos, jb, 0)
        if ka > 0 && kb > 0
            B_new[a, b] = B[ka, kb]
            W_new[a, b] = W[ka, kb]
        elseif a == b
            B_new[a, a] = d[ja]
            W_new[a, a] = 1 / d[ja]
        end
    end
    return B_new, W_new
end

function _symmetrize!(A::AbstractMatrix)
    for j in axes(A, 2), i in 1:(j - 1)
        A[i, j] = A[j, i] = (A[i, j] + A[j, i]) / 2
    end
    return A
end
