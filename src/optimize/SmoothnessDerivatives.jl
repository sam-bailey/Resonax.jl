# Analytic first and second derivatives of the background smoothness penalty of one
# sector (`background_smoothness_penalty`).
#
# At each grid energy E_k the penalty takes the singular values of
# J = M⁻¹ dM, with M = I - R diag(l) and dM = -R diag(dl) - diag(r1 ⊙ l), through the
# Hermitian Gram matrix G = Jᴴ J: F(G) = Σ_i φ(λ_i(G)). R = R0 + (E_k - E_ref) diag(r1)
# is linear in the background entries θ, so M and dM are linear in θ and
#
#     J̇_a  = M⁻¹ (dṀ_a - Ṁ_a J),       J̈_ab = -M⁻¹ (Ṁ_a J̇_b + Ṁ_b J̇_a),
#     Ġ_a  = J̇_aᴴ J + Jᴴ J̇_a.
#
# With ∇F = V diag(φ'(λ)) Vᴴ and the Daleckii-Krein divided differences Φ of φ':
#
#     ∂F/∂θ_a      = 2 Re tr(∇F Jᴴ J̇_a)
#     ∂²F/∂θ_a∂θ_b = 2 Re tr(∇F J̇_aᴴ J̇_b) + 2 Re tr(∇F Jᴴ J̈_ab)
#                    + Σ_ij Φ_ij (Vᴴ Ġ_a V)_ij conj((Vᴴ Ġ_b V)_ij).
#
# These are the derivatives that nested `ForwardDiff` takes through the custom
# Daleckii-Krein rules of `_spectral_sum` and `_spectral_grad`, with the same
# divided-difference threshold, so the two agree to rounding.

# φ' and the divided differences of φ' for the combined penalty w φ_cubic + w_wall φ_wall.
function _smooth_phi_derivs!(dφ::Vector{Float64}, Φ::Matrix{Float64}, λ::AbstractVector{Float64}, sm::SectorSmoothnessSpec, w_val::Float64, w_wall::Float64)
    n = length(λ)
    dφ_of(l) = w_val * _dphi(l, sm.r_soft, sm.r_hard, sm.r_wall, :cubic) + w_wall * _dphi(l, sm.r_soft, sm.r_hard, sm.r_wall, :wall)
    ddφ_of(l) = w_val * _ddphi(l, sm.r_soft, sm.r_hard, sm.r_wall, :cubic) + w_wall * _ddphi(l, sm.r_soft, sm.r_hard, sm.r_wall, :wall)
    @inbounds for i in 1:n
        dφ[i] = dφ_of(λ[i])
    end
    @inbounds for j in 1:n, i in 1:n
        diff = λ[i] - λ[j]
        scale = max(1.0, abs(λ[i]), abs(λ[j]))
        if abs(diff) <= 1.0e-6 * scale
            # Each part of the rule uses its own threshold test; the parts share it.
            Φ[i, j] = ddφ_of(0.5 * (λ[i] + λ[j]))
        else
            Φ[i, j] = (dφ[i] - dφ[j]) / diff
        end
    end
    return dφ, Φ
end

"""
    _smoothness_derivatives(spec, sector, s, bg_local, sm_specs, sm_arrays, weight; hessian) -> (gradient, hessian)

Return the gradient and, if `hessian`, the Hessian of the smoothness penalty of sector
`s` (`sm_specs` and `sm_arrays` hold the specs of this sector only) with respect to the
background entries `bg_local` of the sector's flat block. `sector` is the primal
`SectorParams` of the sector.
"""
function _smoothness_derivatives(
        spec::ProblemSpec, sector::SectorParams{Float64}, s::Int, bg_local::Vector{Int},
        sm_specs::AbstractVector{SectorSmoothnessSpec}, sm_arrays::AbstractVector{SectorSmoothnessArrays},
        weight::Real; hessian::Bool,
    )
    sector_spec = spec.sectors[s]
    n_c = length(sector_spec.ells)
    n_dir = length(bg_local)
    grad = zeros(n_dir)
    H = hessian ? zeros(n_dir, n_dir) : nothing
    w_val = Float64(weight)
    w_wall = max(10.0, 0.1 * w_val)

    # Each background entry is one entry of R0 (and its mirror) or of r1.
    has_slope = sector_spec.has_background_slope
    first_bg = length(sector.energies_mev) + length(sector.gammas)
    n_triu = length(sector.r0_triu)
    tri_rows, tri_cols = triu_indices(n_c)
    r0_full = _unpack_r0_generic(sector.r0_triu, n_c)

    for (sm, arr) in zip(sm_specs, sm_arrays)
        ch = isempty(sm.channel_indices) ? collect(1:n_c) : sm.channel_indices
        n = length(ch)
        r0 = r0_full[ch, ch]
        r1 = has_slope ? sector.r1_diag[ch] : zeros(n)
        dR0 = zeros(n, n, n_dir)
        dR1 = zeros(n, n_dir)
        pos = Dict(c => i for (i, c) in enumerate(ch))
        for (a, li) in enumerate(bg_local)
            off = li - first_bg
            if off <= n_triu
                ci, cj = tri_rows[off], tri_cols[off]
                (haskey(pos, ci) && haskey(pos, cj)) || continue
                dR0[pos[ci], pos[cj], a] = 1.0
                dR0[pos[cj], pos[ci], a] = 1.0
            elseif has_slope
                ci = off - n_triu
                haskey(pos, ci) && (dR1[pos[ci], a] = 1.0)
            end
        end

        M = zeros(ComplexF64, n, n)
        dM = zeros(ComplexF64, n, n)
        Jd = zeros(ComplexF64, n, n, n_dir)   # J̇_a
        Md = zeros(ComplexF64, n, n, n_dir)   # Ṁ_a
        Gh = zeros(ComplexF64, n, n, n_dir)   # Vᴴ Ġ_a V
        tmp = zeros(ComplexF64, n, n)
        dφ = zeros(n)
        Φ = zeros(n, n)
        for k in eachindex(arr.energies_ex_mev)
            de = arr.energies_ex_mev[k] - sector_spec.background_reference_mev
            lb = view(arr.l_minus_b, k, :)
            dl = view(arr.dl_de, k, :)
            for j in 1:n, i in 1:n
                rij = r0[i, j] + (i == j ? de * r1[i] : 0.0)
                M[i, j] = (i == j ? 1.0 : 0.0) - rij * lb[j]
                dM[i, j] = -rij * dl[j] - (i == j ? r1[i] * lb[i] : 0.0)
            end
            Mf = lu(M)
            J = Mf \ dM
            G = J' * J
            eig = eigen(Hermitian(0.5 .* (G .+ G')))
            λ, V = eig.values, eig.vectors
            _smooth_phi_derivs!(dφ, Φ, λ, sm, w_val, w_wall)
            ∇F = V * (dφ .* V')
            # J̇_a = M⁻¹ (dṀ_a - Ṁ_a J) for all directions.
            for a in 1:n_dir, j in 1:n, i in 1:n
                ṙ = dR0[i, j, a] + (i == j ? de * dR1[i, a] : 0.0)
                Md[i, j, a] = -ṙ * lb[j]
                Jd[i, j, a] = -ṙ * dl[j] - (i == j ? dR1[i, a] * lb[i] : 0.0)
            end
            for a in 1:n_dir
                mul!(view(Jd, :, :, a), view(Md, :, :, a), J, -1, true)
            end
            ldiv!(Mf, reshape(Jd, n, :))
            # Gradient: 2 Re tr(∇F Jᴴ J̇_a) = 2 Re Σ K ⊙ J̇_a with K = (∇F Jᴴ)ᵀ.
            K = transpose(∇F * J')
            for a in 1:n_dir
                acc = zero(ComplexF64)
                for j in 1:n, i in 1:n
                    acc += K[i, j] * Jd[i, j, a]
                end
                grad[a] += 2.0 * real(acc)
            end
            hessian || continue

            Jc = reshape(Jd, n * n, n_dir)
            # 2 Re tr(∇F J̇_aᴴ J̇_b) = 2 Re ⟨J̇_a, J̇_b ∇F⟩.
            JdF = similar(Jd)
            for a in 1:n_dir
                mul!(view(JdF, :, :, a), view(Jd, :, :, a), ∇F)
            end
            H .+= 2.0 .* real.(Jc' * reshape(JdF, n * n, n_dir))
            # 2 Re tr(∇F Jᴴ J̈_ab) = -2 Re [tr(Q Ṁ_a J̇_b) + tr(Q Ṁ_b J̇_a)], Q = ∇F Jᴴ M⁻¹.
            Q = (Mf' \ (J * ∇F))'
            U = similar(Jd)
            for a in 1:n_dir
                mul!(tmp, Q, view(Md, :, :, a))
                U[:, :, a] .= transpose(tmp)
            end
            P = transpose(reshape(U, n * n, n_dir)) * Jc
            H .-= 2.0 .* real.(P .+ transpose(P))
            # Daleckii-Krein term with Ĝ_a = Vᴴ (J̇_aᴴ J + Jᴴ J̇_a) V.
            JV = J * V
            for a in 1:n_dir
                mul!(tmp, view(Jd, :, :, a), V)
                Ga = view(Gh, :, :, a)
                mul!(Ga, tmp', JV)
                Ga .+= Ga'
            end
            Gc = reshape(Gh, n * n, n_dir)
            ΦG = vec(Φ) .* Gc
            H .+= real.(Gc' * ΦG)
        end
    end
    return grad, H
end
