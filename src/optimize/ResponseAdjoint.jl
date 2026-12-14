# Analytic first and second derivatives of the reduced R-matrix response of one sector.
#
# On every path (real axis, analytic-fold contour, mirror) the transition block of a
# sector is t = c + κ ⊙ X, where c and κ are fixed at each node and X is the response
#
#     B  = I - R Λ,                R  = R0 + (e - e_ref) diag(r1),  Λ = diag(L)
#     X0 = B⁻¹ R,                  G  = B⁻¹ g
#     D  = M - e N - iΔ - gᵀ Λ G     (D_jj = 1 for a decoupled level)
#     S  = D⁻¹ Gᵀ,                 X  = X0 + G S
#
# L, e and Δ are fixed at each node. Z = (M, N, g, R0, r1) holds the small real matrices
# that carry all parameter dependence of the sector: Brune's (M, N, g_eff) for an
# observed sector, and (diag E_λ, I, γ) for a formal sector, where Δ = diag(h) on the
# fold contour. All maps are holomorphic, so the adjoints use the plain transpose: a
# cotangent X̄ means the first-order change Re Σ X̄ ⊙ δX.
#
# The data use only the rows of X whose channel is in the entrance pair (`in_ch`), so
# the kernels compute X_in = X[in_ch, :] and take the cotangent X̄_r of X_in. Two
# identities keep the work small: X0 is symmetric, and I + X0 Λ = B⁻¹. Thus
# Ẋ0 = B⁻¹ Ṙ B⁻ᵀ and the background cotangent is R̄ = B⁻¹[in, :]ᵀ X̄_r B⁻¹ + Ḡ' (Λ G)ᵀ.
#
# See docs/src/design/optimizer.md.

# The small matrices Z of one sector. `r0` is the full symmetric matrix.
struct _SectorZ{T}
    M::Matrix{T}
    N::Matrix{T}
    g::Matrix{T}
    r0::Matrix{T}
    r1::Vector{T}
end

function _sector_z(spec::ProblemSpec, s::Int, sector::SectorParams{T}) where {T}
    FT = float(T)
    sector_spec = spec.sectors[s]
    n_ch, n_lvl = size(sector.gammas)
    r0 = sector_spec.has_background ? Matrix{FT}(_unpack_r0_generic(sector.r0_triu, n_ch)) : zeros(FT, n_ch, n_ch)
    r1 = sector_spec.has_background && sector_spec.has_background_slope ? Vector{FT}(sector.r1_diag) : zeros(FT, n_ch)
    if sector.observed
        st = brune_sector_state(spec, sector_spec, sector)
        return _SectorZ{FT}(Matrix{FT}(st.m_mat), Matrix{FT}(st.n_mat), Matrix{FT}(st.g_eff), r0, r1)
    end
    M = zeros(FT, n_lvl, n_lvl)
    N = zeros(FT, n_lvl, n_lvl)
    for j in 1:n_lvl
        M[j, j] = sector.energies_mev[j]
        N[j, j] = one(FT)
    end
    return _SectorZ{FT}(M, N, Matrix{FT}(sector.gammas), r0, r1)
end

_z_flat(z::_SectorZ) = vcat(vec(z.M), vec(z.N), vec(z.g), vec(z.r0), z.r1)

# Levels with zero amplitudes in every channel. Their row and column of D are replaced
# by the unit row and column.
_decoupled_levels(sector::SectorParams) = Bool[all(iszero, view(sector.gammas, :, j)) for j in axes(sector.gammas, 2)]

# --------------------------------------------------------------------------
# Inputs of the response at the nodes of one data group
# --------------------------------------------------------------------------

# Fixed inputs of all response evaluations of one sector in one data group. Evaluation
# `k` belongs to node `node[k]`. Its `target` is 0 (t = c + κX and t̃ = conj(t)), 1 (t
# only) or 2 (t̃ = conj(c + κX)). `κ` and `c` hold only the entrance rows.
mutable struct _SectorInputs
    node::Vector{Int}
    target::Vector{Int8}
    e::Vector{ComplexF64}
    L::Matrix{ComplexF64}       # (n_ch, n_eval)
    κ::Array{ComplexF64, 3}     # (n_in, n_ch, n_eval)
    c::Array{ComplexF64, 3}     # (n_in, n_ch, n_eval)
    iΔ::Matrix{ComplexF64}      # (n_lvl, n_lvl), the same at all nodes of the group
    # The primal state of each evaluation that the adjoint needs (`_save_primal!`).
    # Sized on the first use.
    Bi::Array{ComplexF64, 3}    # (n_ch, n_ch, n_eval)
    G::Array{ComplexF64, 3}     # (n_ch, n_lvl, n_eval)
    Di::Array{ComplexF64, 3}    # (n_lvl, n_lvl, n_eval)
    S::Array{ComplexF64, 3}     # (n_lvl, n_ch, n_eval)
end

_n_eval(inp::_SectorInputs) = length(inp.node)

function _SectorInputs(n_ch::Int, n_in::Int, n_lvl::Int, n_eval::Int)
    cz(dims...) = zeros(ComplexF64, dims...)
    return _SectorInputs(
        zeros(Int, n_eval), zeros(Int8, n_eval), zeros(ComplexF64, n_eval),
        cz(n_ch, n_eval), cz(n_in, n_ch, n_eval), cz(n_in, n_ch, n_eval), cz(n_lvl, n_lvl),
        cz(n_ch, n_ch, 0), cz(n_ch, n_lvl, 0), cz(n_lvl, n_lvl, 0), cz(n_lvl, n_ch, 0),
    )
end

# Resize `inp` to `n_eval` evaluations. The contents are undefined afterwards.
function _resize_inputs!(inp::_SectorInputs, n_eval::Int)
    _n_eval(inp) == n_eval && return inp
    resize!(inp.node, n_eval)
    resize!(inp.target, n_eval)
    resize!(inp.e, n_eval)
    inp.L = similar(inp.L, size(inp.L, 1), n_eval)
    inp.κ = similar(inp.κ, size(inp.κ, 1), size(inp.κ, 2), n_eval)
    inp.c = similar(inp.c, size(inp.c, 1), size(inp.c, 2), n_eval)
    return inp
end

# Make room for the primal state of every evaluation of `inp`.
function _size_primal_cache!(inp::_SectorInputs, blk)
    C, N, K = blk.n_ch, blk.n_lvl, _n_eval(inp)
    size(inp.Bi, 3) == K && return inp
    C_bg = blk.has_bg ? C : 0
    inp.Bi = Array{ComplexF64}(undef, C_bg, C_bg, K)
    inp.G = Array{ComplexF64}(undef, C, N, K)
    inp.Di = Array{ComplexF64}(undef, N, N, K)
    inp.S = Array{ComplexF64}(undef, N, C, K)
    return inp
end

# --------------------------------------------------------------------------
# Work buffers of one sector
# --------------------------------------------------------------------------

# Tangent arrays use the layout (rows, n_s, cols): entry [i, a, j] is the (i, j) entry
# of the tangent along direction a. Then a left product is one matrix product on
# (rows, n_s * cols) and a right product is one matrix product on (rows * n_s, cols).
#
# Z copies R0 and r1 from θ, so Ṙ is zero along a level direction and has one or two
# entries along a background direction. `bg_dirs` lists the background directions and
# `bg_entries[k]` the entries (p, q, v0, v1) of Ṙ along `bg_dirs[k]`:
# Ṙ[p, q] = v0 + (e - e_ref) v1. The products with Ṙ are then sparse.
mutable struct _SectorHessWork
    n_s::Int
    dM::Array{ComplexF64, 3}     # (N, n_s, N)
    dN::Array{ComplexF64, 3}     # (N, n_s, N)
    dg::Array{ComplexF64, 3}     # (C, n_s, N)
    bg_dirs::Vector{Int}
    bg_entries::Vector{Vector{Tuple{Int, Int, Float64, Float64}}}
    Xd::Array{ComplexF64, 3}     # Ẋ_in (n_in, n_s, C)
    tCN::Array{ComplexF64, 3}    # (C, n_s, N)
    Gd::Array{ComplexF64, 3}     # Ġ (C, n_s, N)
    Gdin::Array{ComplexF64, 3}   # Ġ[in, :, :] (n_in, n_s, N)
    Dd::Array{ComplexF64, 3}     # Ḋ (N, n_s, N)
    tNN::Array{ComplexF64, 3}    # (N, n_s, N)
    Gdt::Array{ComplexF64, 3}    # Ġᵀ (N, n_s, C)
    Sd::Array{ComplexF64, 3}     # Ṡ (N, n_s, C)
    U1::Array{ComplexF64, 3}     # (N, n_s, n_in)
    V1::Array{ComplexF64, 3}     # (N, n_s, n_in)
    V3::Array{ComplexF64, 3}     # Λ Ġ (C, n_s, N)
    U3::Array{ComplexF64, 3}     # ġ Y (C, n_s, n_in)
    W3::Array{ComplexF64, 3}     # Λ Ġ S X̄_rᵀ (C, n_s, n_in)
    Ud::Array{ComplexF64, 3}     # (C, n_s, 1), one decoupled level
    Vd::Array{ComplexF64, 3}     # (C, n_s, 1)
    Y::Matrix{ComplexF64}        # D⁻ᵀ G[in, :]ᵀ (N, n_in)
    SX::Matrix{ComplexF64}       # S X̄_rᵀ (N, n_in)
    K1::Matrix{ComplexF64}       # B⁻¹[in, :]ᵀ X̄_r B⁻¹ (C, C)
    # The real batch of the second-order term: P += Ubᵀ Vb.
    Ub::Matrix{Float64}
    Vb::Matrix{Float64}
    n_batch::Int
    P::Matrix{Float64}           # (n_s, n_s)
end

mutable struct _SectorWork
    n_ch::Int
    n_lvl::Int
    in_ch::Vector{Int}
    # Z at the current point.
    M::Matrix{Float64}
    Nm::Matrix{Float64}
    g::Matrix{Float64}
    r0::Matrix{Float64}
    r1::Vector{Float64}
    gc::Matrix{ComplexF64}
    decoupled::Vector{Bool}
    # Primal intermediates at one evaluation.
    R::Matrix{ComplexF64}
    B::Matrix{ComplexF64}
    piv::Vector{Int}
    Bi::Matrix{ComplexF64}
    Bin::Matrix{ComplexF64}     # B⁻¹[in, :]
    G::Matrix{ComplexF64}
    Gin::Matrix{ComplexF64}     # G[in, :]
    LG::Matrix{ComplexF64}
    Lg::Matrix{ComplexF64}
    D::Matrix{ComplexF64}
    dpiv::Vector{Int}
    sc::Vector{Float64}
    Di::Matrix{ComplexF64}
    S::Matrix{ComplexF64}
    X::Matrix{ComplexF64}       # X_in (n_in, C)
    # Adjoint intermediates.
    Xbar::Matrix{ComplexF64}    # X̄_r (n_in, C)
    tNC::Matrix{ComplexF64}
    tinN::Matrix{ComplexF64}
    tinC::Matrix{ComplexF64}
    λS::Matrix{ComplexF64}
    Dbar::Matrix{ComplexF64}
    Gbar::Matrix{ComplexF64}
    λG::Matrix{ComplexF64}
    Rbar::Matrix{ComplexF64}
    # Cotangents of Z, summed over the evaluations.
    Mbar::Matrix{ComplexF64}
    Nbar::Matrix{ComplexF64}
    gbar::Matrix{ComplexF64}
    r0bar::Matrix{ComplexF64}
    r1bar::Vector{ComplexF64}
    hess::Union{Nothing, _SectorHessWork}
end

function _SectorWork(n_ch::Int, n_lvl::Int, in_ch::Vector{Int})
    C, N, n_in = n_ch, n_lvl, length(in_ch)
    cz(dims...) = zeros(ComplexF64, dims...)
    return _SectorWork(
        C, N, in_ch,
        zeros(N, N), zeros(N, N), zeros(C, N), zeros(C, C), zeros(C), cz(C, N), falses(N),
        cz(C, C), cz(C, C), zeros(Int, C), cz(C, C), cz(n_in, C), cz(C, N), cz(n_in, N), cz(C, N), cz(C, N),
        cz(N, N), zeros(Int, N), zeros(N), cz(N, N), cz(N, C), cz(n_in, C),
        cz(n_in, C), cz(N, C), cz(n_in, N), cz(n_in, C), cz(N, C), cz(N, N), cz(C, N), cz(C, N), cz(C, C),
        cz(N, N), cz(N, N), cz(C, N), cz(C, C), cz(C),
        nothing,
    )
end

# The number of rows of the real batch that one evaluation adds.
function _batch_rows(w::_SectorWork)
    C, N, n_in = w.n_ch, w.n_lvl, length(w.in_ch)
    N == 0 && return 0
    return 2 * N * n_in + 2 * C * n_in + 2 * C * count(w.decoupled)
end

const _BATCH_ROWS = 4096

function _hess_work!(w::_SectorWork, n_s::Int)
    h = w.hess
    h !== nothing && h.n_s == n_s && return h
    C, N, n_in = w.n_ch, w.n_lvl, length(w.in_ch)
    cz(dims...) = zeros(ComplexF64, dims...)
    rows = max(_BATCH_ROWS, 2 * N * n_in + 2 * C * n_in + 2 * C * N)
    h = _SectorHessWork(
        n_s,
        cz(N, n_s, N), cz(N, n_s, N), cz(C, n_s, N), Int[], Vector{Tuple{Int, Int, Float64, Float64}}[],
        cz(n_in, n_s, C), cz(C, n_s, N), cz(C, n_s, N), cz(n_in, n_s, N),
        cz(N, n_s, N), cz(N, n_s, N), cz(N, n_s, C), cz(N, n_s, C),
        cz(N, n_s, n_in), cz(N, n_s, n_in), cz(C, n_s, N), cz(C, n_s, n_in), cz(C, n_s, n_in), cz(C, n_s, 1), cz(C, n_s, 1),
        cz(N, n_in), cz(N, n_in), cz(C, C),
        zeros(rows, n_s), zeros(rows, n_s), 0, zeros(n_s, n_s),
    )
    w.hess = h
    return h
end

# Set the Z of the current point and clear the cotangents.
function _set_z!(w::_SectorWork, z::_SectorZ{Float64}, decoupled::AbstractVector{Bool})
    copyto!(w.M, z.M)
    copyto!(w.Nm, z.N)
    copyto!(w.g, z.g)
    copyto!(w.r0, z.r0)
    copyto!(w.r1, z.r1)
    w.gc .= w.g
    copyto!(w.decoupled, decoupled)
    fill!(w.Mbar, 0)
    fill!(w.Nbar, 0)
    fill!(w.gbar, 0)
    fill!(w.r0bar, 0)
    fill!(w.r1bar, 0)
    return w
end

# Fill the Z tangents of `h` from the Jacobian of `_z_flat` (rows of Z, n_s columns),
# and the sparse Ṙ of each background direction.
function _set_z_tangents!(h::_SectorHessWork, jac::AbstractMatrix{Float64}, C::Int, N::Int)
    off = 0
    @inbounds for j in 1:N, i in 1:N, a in 1:h.n_s
        h.dM[i, a, j] = jac[off + (j - 1) * N + i, a]
    end
    off += N * N
    @inbounds for j in 1:N, i in 1:N, a in 1:h.n_s
        h.dN[i, a, j] = jac[off + (j - 1) * N + i, a]
    end
    off += N * N
    @inbounds for j in 1:N, i in 1:C, a in 1:h.n_s
        h.dg[i, a, j] = jac[off + (j - 1) * C + i, a]
    end
    off += C * N
    empty!(h.bg_dirs)
    empty!(h.bg_entries)
    for a in 1:h.n_s
        entries = Tuple{Int, Int, Float64, Float64}[]
        for q in 1:C, p in 1:C
            v0 = jac[off + (q - 1) * C + p, a]
            v1 = p == q ? jac[off + C * C + p, a] : 0.0
            (v0 != 0.0 || v1 != 0.0) && push!(entries, (p, q, v0, v1))
        end
        isempty(entries) && continue
        push!(h.bg_dirs, a)
        push!(h.bg_entries, entries)
    end
    return h
end

# --------------------------------------------------------------------------
# Batched products on tangent arrays
# --------------------------------------------------------------------------

# Y[:, a, :] = A * T[:, a, :] (+ β Y) for every direction a.
function _lmul3!(Y::Array{ComplexF64, 3}, A::AbstractMatrix, T::Array{ComplexF64, 3}, α = true, β = false)
    mul!(reshape(Y, size(Y, 1), :), A, reshape(T, size(T, 1), :), α, β)
    return Y
end

# Y[:, a, :] = T[:, a, :] * A (+ β Y) for every direction a.
function _rmul3!(Y::Array{ComplexF64, 3}, T::Array{ComplexF64, 3}, A::AbstractMatrix, α = true, β = false)
    mul!(reshape(Y, :, size(Y, 3)), reshape(T, :, size(T, 3)), A, α, β)
    return Y
end

# Y[:, a, :] = T[:, a, :]ᵀ for every direction a.
function _transpose3!(Y::Array{ComplexF64, 3}, T::Array{ComplexF64, 3})
    @inbounds for j in axes(T, 3), a in axes(T, 2), i in axes(T, 1)
        Y[j, a, i] = T[i, a, j]
    end
    return Y
end

# Add Re Σ_entries U[:, a, :] ⊙ V[:, b, :] to the real batch: rows Re U and Im U of
# U, and rows Re V and -Im V of V.
function _batch_push!(h::_SectorHessWork, U::Array{ComplexF64, 3}, V::Array{ComplexF64, 3})
    r, n_s, c = size(U)
    m = r * c
    k0 = h.n_batch
    @inbounds for a in 1:n_s
        k = k0
        for j in 1:c, i in 1:r
            k += 1
            u = U[i, a, j]
            v = V[i, a, j]
            h.Ub[k, a] = real(u)
            h.Ub[k + m, a] = imag(u)
            h.Vb[k, a] = real(v)
            h.Vb[k + m, a] = -imag(v)
        end
    end
    h.n_batch = k0 + 2m
    return h
end

function _batch_flush!(h::_SectorHessWork)
    k = h.n_batch
    k == 0 && return h
    mul!(h.P, transpose(view(h.Ub, 1:k, :)), view(h.Vb, 1:k, :), true, true)
    h.n_batch = 0
    return h
end

# --------------------------------------------------------------------------
# Kernels at one evaluation
# --------------------------------------------------------------------------

# Store the primal state of evaluation `k` after `_resp_primal!`.
function _save_primal!(inp::_SectorInputs, w::_SectorWork, blk, k::Int)
    C, N = w.n_ch, w.n_lvl
    if blk.has_bg
        @inbounds for j in 1:C, i in 1:C
            inp.Bi[i, j, k] = w.Bi[i, j]
        end
    end
    N == 0 && return nothing
    @inbounds for j in 1:N, c in 1:C
        inp.G[c, j, k] = w.G[c, j]
    end
    @inbounds for j in 1:N, i in 1:N
        inp.Di[i, j, k] = w.Di[i, j]
    end
    @inbounds for j in 1:C, i in 1:N
        inp.S[i, j, k] = w.S[i, j]
    end
    return nothing
end

# Restore the primal state of evaluation `k` that `_resp_adjoint!` reads, from the
# state that `_save_primal!` stored. The result is the same, bit for bit, as a new
# call of `_resp_primal!`.
function _load_primal!(w::_SectorWork, blk, inp::_SectorInputs, k::Int)
    C, N = w.n_ch, w.n_lvl
    if blk.has_bg
        @inbounds for j in 1:C, i in 1:C
            w.Bi[i, j] = inp.Bi[i, j, k]
        end
        @inbounds for j in 1:C, (r, i) in enumerate(w.in_ch)
            w.Bin[r, j] = w.Bi[i, j]
        end
    end
    N == 0 && return w
    L = view(inp.L, :, k)
    @inbounds for j in 1:N, c in 1:C
        G = inp.G[c, j, k]
        w.G[c, j] = G
        w.LG[c, j] = L[c] * G
        w.Lg[c, j] = L[c] * w.g[c, j]
    end
    @inbounds for j in 1:N, i in 1:N
        w.Di[i, j] = inp.Di[i, j, k]
    end
    @inbounds for j in 1:C, i in 1:N
        w.S[i, j] = inp.S[i, j, k]
    end
    @inbounds for j in 1:N, (r, i) in enumerate(w.in_ch)
        w.Gin[r, j] = w.G[i, j]
    end
    return w
end

# Primal response at the evaluation `k` of `inp`: sets B⁻¹, G, D⁻¹, S and X_in.
function _resp_primal!(w::_SectorWork, blk, inp::_SectorInputs, k::Int)
    C, N = w.n_ch, w.n_lvl
    e = inp.e[k]
    L = view(inp.L, :, k)
    if blk.has_bg
        de = e - blk.e_ref
        R, B = w.R, w.B
        @inbounds for j in 1:C, i in 1:C
            R[i, j] = w.r0[i, j]
        end
        @inbounds for c in 1:C
            R[c, c] += de * w.r1[c]
        end
        @inbounds for j in 1:C, i in 1:C
            B[i, j] = (i == j ? one(ComplexF64) : zero(ComplexF64)) - R[i, j] * L[j]
        end
        _small_lu!(B, w.piv, C)
        _small_lu_inv!(w.Bi, B, w.piv, C)
        @inbounds for j in 1:C, (r, i) in enumerate(w.in_ch)
            w.Bin[r, j] = w.Bi[i, j]
        end
        mul!(w.X, w.Bin, R)
        N > 0 && mul!(w.G, w.Bi, w.gc)
    else
        fill!(w.X, 0)
        N > 0 && copyto!(w.G, w.gc)
    end
    N == 0 && return w
    @inbounds for j in 1:N, c in 1:C
        w.LG[c, j] = L[c] * w.G[c, j]
        w.Lg[c, j] = L[c] * w.g[c, j]
    end
    D = w.D
    mul!(D, transpose(w.gc), w.LG, -1, false)
    @inbounds for j in 1:N, i in 1:N
        D[i, j] += w.M[i, j] - e * w.Nm[i, j] - inp.iΔ[i, j]
    end
    @inbounds for j in 1:N
        w.decoupled[j] && (D[j, j] = one(ComplexF64))
    end
    # Diagonal equilibration, as in `_equilibrate_solve`.
    d_max = 1.0
    @inbounds for i in 1:N
        d_max = max(d_max, abs(D[i, i]))
    end
    eps_ref = eps(Float64) * d_max
    @inbounds for i in 1:N
        w.sc[i] = 1.0 / sqrt(max(abs(D[i, i]), eps_ref))
    end
    @inbounds for j in 1:N, i in 1:N
        D[i, j] *= w.sc[i] * w.sc[j]
    end
    _small_lu!(D, w.dpiv, N)
    _small_lu_inv!(w.Di, D, w.dpiv, N)
    @inbounds for j in 1:N, i in 1:N
        w.Di[i, j] *= w.sc[i] * w.sc[j]
    end
    mul!(w.S, w.Di, transpose(w.G))
    @inbounds for j in 1:N, (r, i) in enumerate(w.in_ch)
        w.Gin[r, j] = w.G[i, j]
    end
    mul!(w.X, w.Gin, w.S, true, true)
    return w
end

# Adjoint of the response at one evaluation, after `_resp_primal!`: add the cotangents
# of Z for the cotangent `w.Xbar` of X_in.
function _resp_adjoint!(w::_SectorWork, blk, inp::_SectorInputs, k::Int)
    C, N = w.n_ch, w.n_lvl
    e = inp.e[k]
    if N > 0
        mul!(w.tNC, transpose(w.Gin), w.Xbar)
        mul!(w.λS, transpose(w.Di), w.tNC)
        mul!(w.Dbar, w.λS, transpose(w.S), -1, false)
        @inbounds for j in 1:N
            w.decoupled[j] && (w.Dbar[j, j] = 0)
        end
        w.Mbar .+= w.Dbar
        w.Nbar .-= e .* w.Dbar
        mul!(w.gbar, w.LG, transpose(w.Dbar), -1, true)
        # Ḡ = E_in X̄_r Sᵀ + λSᵀ - (Λ g) D̄
        transpose!(w.Gbar, w.λS)
        mul!(w.Gbar, w.Lg, w.Dbar, -1, true)
        mul!(w.tinN, w.Xbar, transpose(w.S))
        @inbounds for j in 1:N, (r, i) in enumerate(w.in_ch)
            w.Gbar[i, j] += w.tinN[r, j]
        end
    end
    if blk.has_bg
        de = e - blk.e_ref
        # R̄ = B⁻¹[in, :]ᵀ X̄_r B⁻¹ + λG (Λ G)ᵀ, λG = B⁻ᵀ Ḡ
        mul!(w.tinC, w.Xbar, w.Bi)
        mul!(w.Rbar, transpose(w.Bin), w.tinC)
        if N > 0
            mul!(w.λG, transpose(w.Bi), w.Gbar)
            w.gbar .+= w.λG
            mul!(w.Rbar, w.λG, transpose(w.LG), true, true)
        end
        w.r0bar .+= w.Rbar
        @inbounds for c in 1:C
            w.r1bar[c] += de * w.Rbar[c, c]
        end
    elseif N > 0
        w.gbar .+= w.Gbar
    end
    return w
end

# Tangents Ẋ_in along all directions at one evaluation, after `_resp_adjoint!`, and the
# second-order term Re⟨X̄, ∂²X⟩ from products of first derivatives, added to `h.P`
# (directly, or through the real batch). Each product or solve of the response adds
# ⟨λ, U_a V_b + U_b V_a⟩ with λ its adjoint and U, V its input tangents. With
# X̄ = E_in X̄_r, Y = D⁻ᵀ G[in, :]ᵀ (so λS = Y X̄_r) and D̄ = -λS Sᵀ:
#
#   S = D⁻¹ Gᵀ and X = G S:  (Ġ[in]ᵀ - Ḋ Y) ⊙ (Ṡ X̄_rᵀ)
#   X0 = B⁻¹ R:              (B⁻¹[in] Ṙ Λ) ⊙ (X̄_r B⁻¹ Ṙ B⁻ᵀ)
#   G = B⁻¹ g and gᵀ Λ G:    (Ṙ λG - ġ D̄) ⊙ (Λ Ġ),
#                            with (ġ D̄) ⊙ V = -(ġ Y) ⊙ (V S X̄_rᵀ)
#
# A decoupled level j has D̄_jj = 0, which adds a term for each such level. The part
# from ∂²Z is added separately.
function _resp_tangents!(w::_SectorWork, h::_SectorHessWork, blk, inp::_SectorInputs, k::Int)
    C, N = w.n_ch, w.n_lvl
    n_s = h.n_s
    n_in = length(w.in_ch)
    e = inp.e[k]
    L = view(inp.L, :, k)
    in_ch = w.in_ch
    Bi = w.Bi
    fill!(h.Xd, 0)
    if blk.has_bg
        de = e - blk.e_ref
        # Ẋ0[in] = B⁻¹[in] Ṙ B⁻ᵀ along the background directions.
        @inbounds for (a, entries) in zip(h.bg_dirs, h.bg_entries)
            for (p, q, v0, v1) in entries
                v = v0 + de * v1
                for m in 1:C, r in 1:n_in
                    h.Xd[r, a, m] += v * w.Bin[r, p] * Bi[m, q]
                end
            end
        end
        # Second-order term of X0 = B⁻¹ R:
        # Σ v v' L[q] K1[p, p'] B⁻¹[q, q'] with K1 = B⁻¹[in]ᵀ X̄_r B⁻¹.
        mul!(w.tinC, w.Xbar, Bi)
        mul!(h.K1, transpose(w.Bin), w.tinC)
        @inbounds for (ib, b) in enumerate(h.bg_dirs), (ia, a) in enumerate(h.bg_dirs)
            acc = zero(ComplexF64)
            for (p, q, v0, v1) in h.bg_entries[ia]
                v = (v0 + de * v1) * L[q]
                for (p2, q2, w0, w1) in h.bg_entries[ib]
                    acc += v * (w0 + de * w1) * h.K1[p, p2] * Bi[q, q2]
                end
            end
            h.P[a, b] += real(acc)
        end
    end
    N == 0 && return h

    # Ġ = B⁻¹ (ġ + Ṙ Λ G)
    copyto!(h.tCN, h.dg)
    if blk.has_bg
        de = e - blk.e_ref
        @inbounds for (a, entries) in zip(h.bg_dirs, h.bg_entries)
            for (p, q, v0, v1) in entries
                v = v0 + de * v1
                for n in 1:N
                    h.tCN[p, a, n] += v * w.LG[q, n]
                end
            end
        end
        _lmul3!(h.Gd, Bi, h.tCN)
    else
        copyto!(h.Gd, h.tCN)
    end
    # Ḋ = Ṁ - e Ṅ - ġᵀ Λ G - (Λ g)ᵀ Ġ
    @inbounds for i in eachindex(h.Dd)
        h.Dd[i] = h.dM[i] - e * h.dN[i]
    end
    _lmul3!(h.Dd, transpose(w.Lg), h.Gd, -1, true)
    _lmul3!(h.tNN, transpose(w.LG), h.dg)
    @inbounds for j in 1:N, a in 1:n_s, i in 1:N
        h.Dd[i, a, j] -= h.tNN[j, a, i]
    end
    @inbounds for j in 1:N
        w.decoupled[j] || continue
        for a in 1:n_s
            h.Dd[j, a, j] = 0
        end
    end
    # Ṡ = D⁻¹ (Ġᵀ - Ḋ S)
    _transpose3!(h.Gdt, h.Gd)
    _rmul3!(h.Gdt, h.Dd, w.S, -1, true)
    _lmul3!(h.Sd, w.Di, h.Gdt)
    # Ẋ_in += Ġ[in] S + G[in] Ṡ
    @inbounds for j in 1:N, a in 1:n_s, (r, i) in enumerate(in_ch)
        h.Gdin[r, a, j] = h.Gd[i, a, j]
    end
    _rmul3!(h.Xd, h.Gdin, w.S, true, true)
    _lmul3!(h.Xd, w.Gin, h.Sd, true, true)

    # Second-order term of S = D⁻¹ Gᵀ and X = G S.
    mul!(h.Y, transpose(w.Di), transpose(w.Gin))
    @inbounds for r in 1:n_in, a in 1:n_s, j in 1:N
        h.U1[j, a, r] = h.Gdin[r, a, j]
    end
    _rmul3!(h.U1, h.Dd, h.Y, -1, true)
    _rmul3!(h.V1, h.Sd, transpose(w.Xbar))
    _batch_push!(h, h.U1, h.V1)

    # Second-order term of G = B⁻¹ g and of gᵀ Λ G, with V3 = Λ Ġ.
    @inbounds for j in 1:N, a in 1:n_s, c in 1:C
        h.V3[c, a, j] = L[c] * h.Gd[c, a, j]
    end
    #   -(ġ D̄) ⊙ V3 = (ġ Y) ⊙ (V3 S X̄_rᵀ) for the rank-n_in part of D̄,
    mul!(h.SX, w.S, transpose(w.Xbar))
    _rmul3!(h.U3, h.dg, h.Y)
    _rmul3!(h.W3, h.V3, h.SX)
    _batch_push!(h, h.U3, h.W3)
    #   and -Δ_jj ġ[:, j] ⊙ V3[:, j] for a decoupled level j, D̄_jj = (λS Sᵀ)_jj + Δ_jj = 0.
    @inbounds for j in 1:N
        w.decoupled[j] || continue
        Δ = zero(ComplexF64)
        for c in 1:C
            Δ += w.λS[j, c] * w.S[j, c]
        end
        for a in 1:n_s, c in 1:C
            h.Ud[c, a, 1] = -Δ * h.dg[c, a, j]
            h.Vd[c, a, 1] = h.V3[c, a, j]
        end
        _batch_push!(h, h.Ud, h.Vd)
    end
    #   (Ṙ λG) ⊙ V3 along the background directions.
    if blk.has_bg
        de = e - blk.e_ref
        @inbounds for (a, entries) in zip(h.bg_dirs, h.bg_entries)
            for b in 1:n_s
                acc = zero(ComplexF64)
                for (p, q, v0, v1) in entries
                    v = v0 + de * v1
                    for n in 1:N
                        acc += v * w.λG[q, n] * h.V3[p, b, n]
                    end
                end
                h.P[a, b] += real(acc)
            end
        end
    end
    size(h.Ub, 1) - h.n_batch < _batch_rows(w) && _batch_flush!(h)
    return h
end
