# Small dense linear algebra without allocation, for the per-node kernels of the
# derivative engine. The matrices have at most a few tens of rows, so plain loops are
# as fast as LAPACK and need no work arrays.

# LU factorization with partial pivoting of the leading n x n block of `A`, in place.
# `piv[k]` is the row that was swapped with row k. The diagonal holds the inverse
# pivots, so that the solves multiply and do not divide.
function _small_lu!(A::AbstractMatrix{T}, piv::AbstractVector{Int}, n::Int = size(A, 1)) where {T}
    @inbounds for k in 1:n
        p = k
        amax = abs2(A[k, k])
        for i in (k + 1):n
            a = abs2(A[i, k])
            if a > amax
                p = i
                amax = a
            end
        end
        piv[k] = p
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
        end
        d = inv(A[k, k])
        A[k, k] = d
        for i in (k + 1):n
            A[i, k] *= d
        end
        for j in (k + 1):n
            akj = A[k, j]
            @simd for i in (k + 1):n
                A[i, j] = muladd(-A[i, k], akj, A[i, j])
            end
        end
    end
    return A
end

# Solve A X = B in place of the leading n x m block of `B`, with `A` and `piv` from
# `_small_lu!`.
function _small_lu_solve!(
        A::AbstractMatrix{T}, piv::AbstractVector{Int}, B::AbstractMatrix{T},
        n::Int = size(A, 1), m::Int = size(B, 2),
    ) where {T}
    @inbounds for j in 1:m
        for k in 1:n
            p = piv[k]
            p != k && ((B[k, j], B[p, j]) = (B[p, j], B[k, j]))
        end
        for k in 1:n
            bkj = B[k, j]
            @simd for i in (k + 1):n
                B[i, j] = muladd(-A[i, k], bkj, B[i, j])
            end
        end
        for k in n:-1:1
            bkj = B[k, j] * A[k, k]
            B[k, j] = bkj
            @simd for i in 1:(k - 1)
                B[i, j] = muladd(-A[i, k], bkj, B[i, j])
            end
        end
    end
    return B
end

# The inverse of the matrix that `_small_lu!` factored, written to `Ai` (n x n).
function _small_lu_inv!(Ai::AbstractMatrix{T}, A::AbstractMatrix{T}, piv::AbstractVector{Int}, n::Int = size(A, 1)) where {T}
    @inbounds for j in 1:n, i in 1:n
        Ai[i, j] = i == j ? one(T) : zero(T)
    end
    return _small_lu_solve!(A, piv, Ai, n, n)
end
