# Analytic first and second derivatives of the reduced R-matrix response of one sector.
#
# On every path (real axis, analytic-fold contour, mirror) the transition block of a
# sector is t = c + κ ⊙ X, where c and κ are fixed at each node and X is the response
#
#     B  = I - R diag(L),          R  = R0 + (e - e_ref) diag(r1)
#     X0 = B⁻¹ R,                  G  = B⁻¹ g
#     D  = M - e N - iΔ - gᵀ diag(L) G     (D_jj = 1 for a decoupled level)
#     S  = D⁻¹ Gᵀ,                 X  = X0 + G S
#
# L, e and Δ are fixed at each node. Z = (M, N, g, R0, r1) holds the small real matrices
# that carry all parameter dependence of the sector: Brune's (M, N, g_eff) for an
# observed sector, and (diag E_λ, I, γ) for a formal sector, where Δ = diag(h) on the
# fold contour. All maps are holomorphic, so the adjoints use the plain transpose: a
# cotangent X̄ means the first-order change Re Σ X̄ ⊙ δX.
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

# Split the columns of the Jacobian of `_z_flat` into tangent arrays.
function _z_tangents(jac::AbstractMatrix{Float64}, n_ch::Int, n_lvl::Int)
    n_s = size(jac, 2)
    k = 0
    take(dims...) = (m = prod(dims); a = reshape(jac[(k + 1):(k + m), :], dims..., n_s); k += m; a)
    M = take(n_lvl, n_lvl)
    N = take(n_lvl, n_lvl)
    g = take(n_ch, n_lvl)
    r0 = take(n_ch, n_ch)
    r1 = take(n_ch)
    return (M = M, N = N, g = g, r0 = r0, r1 = r1)
end

# Fixed data of one sector in one data group.
struct _SectorConst
    iΔ::Matrix{ComplexF64}      # i Δ, (n_lvl x n_lvl)
    decoupled::Vector{Bool}
    has_bg::Bool
    e_ref::Float64
end

function _sector_const(spec::ProblemSpec, s::Int, sector::SectorParams{Float64}, nodes)
    sector_spec = spec.sectors[s]
    n_lvl = length(sector.energies_mev)
    iΔ = zeros(ComplexF64, n_lvl, n_lvl)
    if nodes isa _ComplexNodes
        if sector.observed
            δm = nodes.delta_m[s]
            δm === nothing || (iΔ .= im .* δm)
        else
            for j in 1:n_lvl
                iΔ[j, j] = im * nodes.half_widths[s][j]
            end
        end
    end
    decoupled = sector.observed ? brune_sector_state(spec, sector_spec, sector).decoupled :
        Bool[all(iszero, view(sector.gammas, :, j)) for j in 1:n_lvl]
    return _SectorConst(iΔ, decoupled, sector_spec.has_background, sector_spec.background_reference_mev)
end

# Fixed inputs of the response at one node. `target` is :both (t = c + κX and
# t̃ = conj(t)), :t (t only) or :tt (t̃ = conj(c + κX)).
struct _EvalInput
    L::Vector{ComplexF64}
    e::ComplexF64
    κ::Matrix{ComplexF64}
    c::Matrix{ComplexF64}
    target::Symbol
end

function _eval_inputs(spec::ProblemSpec, s::Int, blk, nodes::_RealNodes, n::Int)
    sector_spec = spec.sectors[s]
    n_ch = blk.n_ch
    per_pair = nodes.coulomb[n]
    L = Vector{ComplexF64}(undef, n_ch)
    p_sqrt = Vector{Float64}(undef, n_ch)
    ω = Vector{ComplexF64}(undef, n_ch)
    for c in 1:n_ch
        pv, sv, cv, spv = per_pair[sector_spec.pair_indices[c]]
        l = sector_spec.ells[c] + 1
        L[c] = (sv[l] - sector_spec.boundary_conditions[c]) + im * pv[l]
        p_sqrt[c] = pv[l] > 0.0 ? sqrt(pv[l]) : 0.0
        ω[c] = cv[l] - im * spv[l]
    end
    κ = Matrix{ComplexF64}(undef, n_ch, n_ch)
    cmat = Matrix{ComplexF64}(undef, n_ch, n_ch)
    k = 0
    for i in 1:n_ch, j in 1:n_ch
        k += 1
        tr = first(blk.tr_range) + k - 1
        ph = nodes.phase[tr, n]
        δ_el = spec.transitions[tr].is_elastic ? 1.0 : 0.0
        cmat[i, j] = ph * (δ_el - (i == j ? ω[i] * ω[j] : zero(ComplexF64)))
        κ[i, j] = -ph * ω[i] * ω[j] * 2im * p_sqrt[i] * p_sqrt[j]
    end
    return (_EvalInput(L, nodes.e_x[n], κ, cmat, :both),)
end

function _eval_inputs(spec::ProblemSpec, s::Int, blk, nodes::_ComplexNodes, n::Int)
    sector_spec = spec.sectors[s]
    s0 = spec.pairs[1].separation_energy_mev
    z = nodes.energies[n]
    coul = nodes.coulomb[n]
    function one_input(shift, pen, amp, pot, energy, target)
        n_ch = blk.n_ch
        L, _ = _sector_l_and_p(sector_spec, shift, pen)
        κ = Matrix{ComplexF64}(undef, n_ch, n_ch)
        cmat = zeros(ComplexF64, n_ch, n_ch)
        for j in 1:n_ch, i in 1:n_ch
            a_i = amp[sector_spec.pair_indices[i], sector_spec.ells[i] + 1]
            a_j = amp[sector_spec.pair_indices[j], sector_spec.ells[j] + 1]
            κ[i, j] = -2im * a_i * a_j
        end
        for i in 1:n_ch
            cmat[i, i] = pot[sector_spec.pair_indices[i], sector_spec.ells[i] + 1]
        end
        return _EvalInput(ComplexF64.(L), energy + s0, κ, cmat, target)
    end
    return (
        one_input(coul.shift, coul.penetrability, coul.amplitude, coul.potential, z, :t),
        one_input(nodes.shift_mirror[n], nodes.penetrability_mirror[n], coul.amplitude_mirror, coul.potential_mirror, conj(z), :tt),
    )
end

# The (n_ch x n_ch) block of transition values `v` (row-major, as the transitions are
# ordered) and back.
_block(v::AbstractVector, n_ch::Int) = transpose(reshape(v, n_ch, n_ch))
_rowmajor(m::AbstractMatrix) = vec(transpose(m))

# X̄ of one response evaluation, from the cotangents of t and t̃ of the sector.
function _response_cotangent(inp::_EvalInput, tb::AbstractVector, ttb::AbstractVector, n_ch::Int)
    tbar = _block(tb, n_ch)
    ttbar = _block(ttb, n_ch)
    inp.target === :both && return inp.κ .* (tbar .+ conj.(ttbar))
    inp.target === :t && return inp.κ .* tbar
    return inp.κ .* conj.(ttbar)
end

# Primal intermediates of the response at one node.
struct _Resp
    de::ComplexF64
    Bi::Matrix{ComplexF64}
    X0::Matrix{ComplexF64}
    G::Matrix{ComplexF64}
    LG::Matrix{ComplexF64}
    Di::Matrix{ComplexF64}
    S::Matrix{ComplexF64}
    X::Matrix{ComplexF64}
end

# Inverse of D with the diagonal equilibration of `_equilibrate_solve`.
function _equilibrated_inv(D::Matrix{ComplexF64})
    n = size(D, 1)
    d_mag = Float64[abs(D[i, i]) for i in 1:n]
    eps_ref = eps(Float64) * max(1.0, maximum(d_mag))
    sc = Float64[1.0 / sqrt(max(d_mag[i], eps_ref)) for i in 1:n]
    return sc .* inv(sc .* D .* transpose(sc)) .* transpose(sc)
end

function _resp_primal(z::_SectorZ{Float64}, k::_SectorConst, inp::_EvalInput)
    L, e = inp.L, inp.e
    n_ch, n_lvl = size(z.g)
    de = e - k.e_ref
    if k.has_bg
        R = ComplexF64.(z.r0)
        for c in 1:n_ch
            R[c, c] += de * z.r1[c]
        end
        Bi = inv(Matrix{ComplexF64}(I, n_ch, n_ch) .- R .* transpose(L))
        X0 = Bi * R
        G = Bi * z.g
    else
        Bi = zeros(ComplexF64, 0, 0)
        X0 = zeros(ComplexF64, n_ch, n_ch)
        G = ComplexF64.(z.g)
    end
    LG = L .* G
    if n_lvl == 0
        e0 = zeros(ComplexF64, 0, 0)
        return _Resp(de, Bi, X0, G, LG, e0, zeros(ComplexF64, 0, n_ch), X0)
    end
    D = z.M .- e .* z.N .- k.iΔ .- transpose(z.g) * LG
    for j in 1:n_lvl
        k.decoupled[j] && (D[j, j] = one(ComplexF64))
    end
    Di = _equilibrated_inv(D)
    S = Di * transpose(G)
    return _Resp(de, Bi, X0, G, LG, Di, S, X0 .+ G * S)
end

# Adjoint of the response: add the cotangents of Z to `zbar` and return the
# cotangents of the intermediates that the second-order terms need.
function _resp_adjoint!(zbar::_SectorZ{ComplexF64}, z::_SectorZ{Float64}, k::_SectorConst, inp::_EvalInput, r::_Resp, Xbar::Matrix{ComplexF64})
    L = inp.L
    n_ch, n_lvl = size(z.g)
    if n_lvl > 0
        Gbar = Xbar * transpose(r.S)
        λS = transpose(r.Di) * (transpose(r.G) * Xbar)
        Gbar .+= transpose(λS)
        Dbar = -(λS * transpose(r.S))
        for j in 1:n_lvl
            k.decoupled[j] && (Dbar[j, j] = 0)
        end
        zbar.M .+= Dbar
        zbar.N .-= inp.e .* Dbar
        zbar.g .-= r.LG * transpose(Dbar)
        Gbar .-= (L .* z.g) * Dbar
    else
        Gbar = zeros(ComplexF64, n_ch, 0)
        λS = zeros(ComplexF64, 0, n_ch)
        Dbar = zeros(ComplexF64, 0, 0)
    end
    if k.has_bg
        BiT = transpose(r.Bi)
        λG = BiT * Gbar
        λX0 = BiT * Xbar
        zbar.g .+= λG
        Bbar = -(λG * transpose(r.G)) .- λX0 * transpose(r.X0)
        Rbar = λX0 .- Bbar .* transpose(L)
        zbar.r0 .+= Rbar
        for c in 1:n_ch
            zbar.r1[c] += r.de * Rbar[c, c]
        end
    else
        zbar.g .+= Gbar
        λG = zeros(ComplexF64, n_ch, n_lvl)
        λX0 = zeros(ComplexF64, n_ch, n_ch)
    end
    return (λX0 = λX0, λG = λG, Dbar = Dbar, λS = λS)
end

# Batched products over the direction axis of (rows, cols, n_s) arrays.
_lmul(A::AbstractMatrix, Y::AbstractArray{<:Any, 3}) =
    reshape(A * reshape(Y, size(Y, 1), :), size(A, 1), size(Y, 2), size(Y, 3))
_tr3(Y::AbstractArray{<:Any, 3}) = permutedims(Y, (2, 1, 3))
_rmul(Y::AbstractArray{<:Any, 3}, W::AbstractMatrix) = _tr3(_lmul(transpose(W), _tr3(Y)))
_cols(Y::AbstractArray{<:Any, 3}) = reshape(Y, :, size(Y, 3))

# Tangents Ẋ of the response along every column of the Z tangents `dz`, and the
# second-order part Re Σ X̄ ⊙ ∂²X / ∂θ_a ∂θ_b that comes from the products of first
# derivatives (the part from ∂²Z is added separately). Each product or solve of the
# response adds ⟨λ, U_a V_b + U_b V_a⟩, with λ its adjoint and U, V its input tangents.
# Return (Ẋ, H) with Ẋ of size (n_ch, n_ch, n_s) and H of size (n_s, n_s).
function _resp_tangents(z::_SectorZ{Float64}, k::_SectorConst, inp::_EvalInput, r::_Resp, dz, adj, Xbar::Matrix{ComplexF64}; second_order::Bool = true)
    L = inp.L
    n_ch, n_lvl = size(z.g)
    n_s = size(dz.g, 3)
    Lrow = reshape(L, 1, n_ch, 1)
    if k.has_bg
        Rdot = ComplexF64.(dz.r0)
        for a in 1:n_s, c in 1:n_ch
            Rdot[c, c, a] += r.de * dz.r1[c, a]
        end
        Bdot = -(Rdot .* Lrow)
        X0dot = _lmul(r.Bi, Rdot .- _rmul(Bdot, r.X0))
        Gdot = _lmul(r.Bi, dz.g .- _rmul(Bdot, r.G))
    else
        X0dot = zeros(ComplexF64, n_ch, n_ch, n_s)
        Gdot = ComplexF64.(dz.g)
    end
    if n_lvl == 0
        second_order || return X0dot, nothing
        P = k.has_bg ? transpose(_cols(_tr3(_lmul(transpose(adj.λX0), Bdot)))) * _cols(X0dot) : zeros(ComplexF64, n_s, n_s)
        return X0dot, -real.(P .+ transpose(P))
    end
    Ddot = dz.M .- inp.e .* dz.N .- _tr3(_lmul(transpose(r.LG), dz.g)) .- _lmul(transpose(z.g) .* transpose(L), Gdot)
    for j in 1:n_lvl
        k.decoupled[j] && (Ddot[j, j, :] .= 0)
    end
    Sdot = _lmul(r.Di, _tr3(Gdot) .- _rmul(Ddot, r.S))
    Xdot = X0dot .+ _rmul(Gdot, r.S) .+ _lmul(r.G, Sdot)
    second_order || return Xdot, nothing

    P = -(transpose(_cols(_rmul(dz.g, adj.Dbar))) * _cols(L .* Gdot))
    P .+= transpose(_cols(_tr3(_lmul(transpose(Xbar), Gdot)) .- _tr3(_lmul(transpose(adj.λS), Ddot)))) * _cols(Sdot)
    if k.has_bg
        P .-= transpose(_cols(_tr3(_lmul(transpose(adj.λX0), Bdot)))) * _cols(X0dot)
        P .-= transpose(_cols(_tr3(_lmul(transpose(adj.λG), Bdot)))) * _cols(Gdot)
    end
    return Xdot, real.(P .+ transpose(P))
end
