# Observed (Brune) parameter transformations, rational R-matrix solve, and log-determinant barrier.

const _EQUAL_ENERGY_MEV = 1.0e-3

function _lu_solve_generic!(M::Matrix{T}, B::Matrix{T}) where {T <: Number}
    n = size(M, 1)
    m = size(B, 2)
    @inbounds for k in 1:n
        piv = k
        best = _primal_float(abs2(M[k, k]))
        for i in (k + 1):n
            cand = _primal_float(abs2(M[i, k]))
            if cand > best
                best = cand
                piv = i
            end
        end
        if piv != k
            for j in k:n
                M[k, j], M[piv, j] = M[piv, j], M[k, j]
            end
            for j in 1:m
                B[k, j], B[piv, j] = B[piv, j], B[k, j]
            end
        end
        inv_diag = inv(M[k, k])
        for i in (k + 1):n
            factor = M[i, k] * inv_diag
            M[i, k] = zero(T)
            for j in (k + 1):n
                M[i, j] -= factor * M[k, j]
            end
            for j in 1:m
                B[i, j] -= factor * B[k, j]
            end
        end
    end
    @inbounds for k in n:-1:1
        inv_diag = inv(M[k, k])
        for j in 1:m
            acc = B[k, j]
            for c in (k + 1):n
                acc -= M[k, c] * B[c, j]
            end
            B[k, j] = acc * inv_diag
        end
    end
    return B
end

function _small_solve(A::AbstractMatrix{TA}, B::AbstractMatrix{TB}) where {TA <: Number, TB <: Number}
    T = promote_type(TA, TB)
    n, m = size(B)
    size(A, 1) == size(A, 2) == n || throw(DimensionMismatch("incompatible matrix solve sizes"))
    n == 0 && return Matrix{T}(undef, 0, m)
    if n == 1
        inv_a = inv(T(A[1, 1]))
        out = Matrix{T}(undef, 1, m)
        @inbounds for j in 1:m
            out[1, j] = inv_a * T(B[1, j])
        end
        return out
    elseif n == 2
        a11, a12 = T(A[1, 1]), T(A[1, 2])
        a21, a22 = T(A[2, 1]), T(A[2, 2])
        out = Matrix{T}(undef, 2, m)
        if _primal_float(abs2(a11)) >= _primal_float(abs2(a21))
            f = a21 / a11
            denom = a22 - f * a12
            @inbounds for j in 1:m
                b1, b2 = T(B[1, j]), T(B[2, j])
                x2 = (b2 - f * b1) / denom
                x1 = (b1 - a12 * x2) / a11
                out[1, j] = x1
                out[2, j] = x2
            end
        else
            f = a11 / a21
            denom = a12 - f * a22
            @inbounds for j in 1:m
                b1, b2 = T(B[1, j]), T(B[2, j])
                x2 = (b1 - f * b2) / denom
                x1 = (b2 - a22 * x2) / a21
                out[1, j] = x1
                out[2, j] = x2
            end
        end
        return out
    elseif n == 3
        a_inv = inv(SMatrix{3, 3, T}(A))
        return Matrix{T}(a_inv * Matrix{T}(B))
    end
    return _lu_solve_generic!(Matrix{T}(A), Matrix{T}(B))
end

function _small_solve_vec(A::AbstractMatrix{TA}, b::AbstractVector{TB}) where {TA <: Number, TB <: Number}
    T = promote_type(TA, TB)
    n = length(b)
    size(A, 1) == size(A, 2) == n || throw(DimensionMismatch("incompatible vector solve sizes"))
    n == 0 && return Vector{T}(undef, 0)
    if n == 3
        a_inv = inv(SMatrix{3, 3, T}(A))
        return Vector{T}(a_inv * SVector{3, T}(b))
    end
    B = Matrix{T}(undef, n, 1)
    @inbounds for i in 1:n
        B[i, 1] = T(b[i])
    end
    return vec(_small_solve(A, B))
end

# Pure-Julia Cholesky log det(A), returning NaN cleanly when A is not positive definite.
function _cholesky_logdet_or_nan(A::AbstractMatrix{T}) where {T <: Real}
    n = size(A, 1)
    size(A, 2) == n || throw(DimensionMismatch("Cholesky requires a square matrix"))
    n == 0 && return zero(float(T))
    FT = float(T)
    L = zeros(FT, n, n)
    @inbounds for j in 1:n
        s = FT(A[j, j])
        for k in 1:(j - 1)
            v = L[j, k]
            s -= v * v
        end
        (_primal_float(s) <= 0.0 || !isfinite(_primal_float(s))) && return FT(NaN)
        d = sqrt(s)
        L[j, j] = d
        inv_d = inv(d)
        for i in (j + 1):n
            t = FT(A[i, j])
            for k in 1:(j - 1)
                t -= L[i, k] * L[j, k]
            end
            L[i, j] = t * inv_d
        end
    end
    logdet_val = zero(FT)
    @inbounds for j in 1:n
        logdet_val += log(L[j, j])
    end
    return 2 * logdet_val
end

"""
    brune_matrices(energies, amplitudes, shifts, slopes, boundary; r0=nothing, r1_diag=nothing, reference_energy_mev=0.0) -> (M, N)

Compute Brune matrices `(M, N)` of shape `(N_lvl, N_lvl)` from observed level parameters.
"""
function brune_matrices(
        energies::AbstractVector{TE},
        amplitudes::AbstractMatrix{TG},
        shifts::AbstractMatrix{TS},
        slopes::AbstractMatrix{TD},
        boundary::AbstractVector{TB};
        r0::Union{Nothing, AbstractMatrix} = nothing,
        r1_diag::Union{Nothing, AbstractVector} = nothing,
        reference_energy_mev::Real = 0.0,
    ) where {TE <: Number, TG <: Number, TS <: Number, TD <: Number, TB <: Number}
    n_ch, n_lvl = size(amplitudes)
    length(energies) == n_lvl || throw(DimensionMismatch("energies and amplitudes level count differ"))
    size(shifts) == (n_ch, n_lvl) || throw(DimensionMismatch("shifts size mismatch"))
    size(slopes) == (n_ch, n_lvl) || throw(DimensionMismatch("slopes size mismatch"))
    length(boundary) == n_ch || throw(DimensionMismatch("boundary length mismatch"))

    T = float(
        promote_type(
            TE, TG, TS, TD, TB,
            r0 === nothing ? Float64 : eltype(r0),
            r1_diag === nothing ? Float64 : eltype(r1_diag),
            typeof(reference_energy_mev),
        )
    )
    M = Matrix{T}(undef, n_lvl, n_lvl)
    N = Matrix{T}(undef, n_lvl, n_lvl)
    n_lvl == 0 && return M, N

    @inbounds for j in 1:n_lvl
        for i in 1:n_lvl
            if i == j
                N[i, i] = one(T)
                acc = T(energies[i])
                for c in 1:n_ch
                    g_ic = T(amplitudes[c, i])
                    acc += g_ic * g_ic * (T(shifts[c, i]) - T(boundary[c]))
                end
                M[i, i] = acc
            else
                gap = T(energies[i]) - T(energies[j])
                equal = abs(_primal_float(gap)) < _EQUAL_ENERGY_MEV
                acc_n = zero(T)
                acc_m = zero(T)
                for c in 1:n_ch
                    prod_g = T(amplitudes[c, i]) * T(amplitudes[c, j])
                    d_ijc = equal ? 0.5 * (T(slopes[c, i]) + T(slopes[c, j])) :
                        (T(shifts[c, i]) - T(shifts[c, j])) / gap
                    acc_n -= prod_g * d_ijc
                    acc_m += prod_g * (T(shifts[c, j]) - T(energies[j]) * d_ijc - T(boundary[c]))
                end
                N[i, j] = acc_n
                M[i, j] = acc_m
            end
        end
    end

    if r0 !== nothing || r1_diag !== nothing
        q = Matrix{T}(undef, n_ch, n_lvl)
        @inbounds for j in 1:n_lvl, c in 1:n_ch
            q[c, j] = (T(shifts[c, j]) - T(boundary[c])) * T(amplitudes[c, j])
        end
        if r0 !== nothing
            M .-= transpose(q) * T.(r0) * q
        end
        if r1_diag !== nothing
            r1v = T.(r1_diag)
            r1_q = transpose(q) * (r1v .* q)
            ref_e = T(reference_energy_mev)
            @inbounds for j in 1:n_lvl, i in 1:n_lvl
                if i == j
                    M[i, i] -= (T(energies[i]) - ref_e) * r1_q[i, i]
                else
                    N[i, j] -= r1_q[i, j]
                    M[i, j] -= (T(energies[i]) + T(energies[j]) - ref_e) * r1_q[i, j]
                end
            end
        end
    end

    return M, N
end

"""
    brune_effective_amplitudes(energies, amplitudes, shifts, boundary; r0=nothing, r1_diag=nothing, reference_energy_mev=0.0)

Compute effective Brune amplitudes `g_eff = g~ - R_bg(E~) (S(E~) - B) g~`.
"""
function brune_effective_amplitudes(
        energies::AbstractVector{TE},
        amplitudes::AbstractMatrix{TG},
        shifts::AbstractMatrix{TS},
        boundary::AbstractVector{TB};
        r0::Union{Nothing, AbstractMatrix} = nothing,
        r1_diag::Union{Nothing, AbstractVector} = nothing,
        reference_energy_mev::Real = 0.0,
    ) where {TE <: Number, TG <: Number, TS <: Number, TB <: Number}
    T = float(
        promote_type(
            TE, TG, TS, TB,
            r0 === nothing ? Float64 : eltype(r0),
            r1_diag === nothing ? Float64 : eltype(r1_diag),
            typeof(reference_energy_mev),
        )
    )
    g = Matrix{T}(amplitudes)
    (r0 === nothing && r1_diag === nothing) && return g
    n_ch, n_lvl = size(g)
    q = Matrix{T}(undef, n_ch, n_lvl)
    @inbounds for j in 1:n_lvl, c in 1:n_ch
        q[c, j] = (T(shifts[c, j]) - T(boundary[c])) * g[c, j]
    end
    out = copy(g)
    if r0 !== nothing
        out .-= T.(r0) * q
    end
    if r1_diag !== nothing
        r1v = T.(r1_diag)
        ref_e = T(reference_energy_mev)
        @inbounds for j in 1:n_lvl, c in 1:n_ch
            out[c, j] -= (r1v[c] * q[c, j]) * (T(energies[j]) - ref_e)
        end
    end
    return out
end

function level_shifts_and_slopes(
        spec::ProblemSpec, sector_spec::SectorSpec, energies::AbstractVector{T}
    ) where {T <: Number}
    n_ch = length(sector_spec.ells)
    n_lvl = length(energies)
    FT = float(T)
    shifts = Matrix{FT}(undef, n_ch, n_lvl)
    slopes = Matrix{FT}(undef, n_ch, n_lvl)
    n_lvl == 0 && return shifts, slopes

    if !any(sector_spec.free_energies)
        @inbounds for j in 1:n_lvl, i in 1:n_ch
            shifts[i, j] = FT(sector_spec.level_shifts[i, j])
            slopes[i, j] = FT(sector_spec.level_slopes[i, j])
        end
        return shifts, slopes
    end

    @inbounds for i in 1:n_ch
        pair_idx = sector_spec.pair_indices[i]
        ell = sector_spec.ells[i]
        sep = spec.pairs[pair_idx].separation_energy_mev
        exp_i = spec.level_expansions[pair_idx]
        for j in 1:n_lvl
            if sector_spec.free_energies[j]
                exp_i === nothing && throw(ArgumentError("the spec has no level expansion for a floating energy"))
                s_val, ds_val = evaluate_coulomb_shift_and_slope(exp_i, energies[j] - sep, ell)
                shifts[i, j] = s_val
                slopes[i, j] = ds_val
            else
                shifts[i, j] = FT(sector_spec.level_shifts[i, j])
                slopes[i, j] = FT(sector_spec.level_slopes[i, j])
            end
        end
    end
    return shifts, slopes
end

function _sector_bg_arrays_for_brune(sector_spec::SectorSpec, sector::SectorParams{T}) where {T <: Number}
    sector_spec.has_background || return nothing, nothing
    n_ch = length(sector_spec.ells)
    r0 = _unpack_r0_generic(sector.r0_triu, n_ch)
    r1_diag = sector_spec.has_background_slope ? sector.r1_diag : nothing
    return r0, r1_diag
end

# Generic upper-triangular unpacker shared cleanly with RMatrix.jl.
function _unpack_r0_generic(r0_triu::AbstractVector{T}, n_ch::Int) where {T <: Number}
    FT = float(T)
    M = zeros(FT, n_ch, n_ch)
    rows, cols = triu_indices(n_ch)
    @inbounds for (k, (r, c)) in enumerate(zip(rows, cols))
        v = FT(r0_triu[k])
        M[r, c] = v
        M[c, r] = v
    end
    return M
end

"""
    brune_log_det(spec::ProblemSpec, params::Params)

Compute the sum of `log det N` over all observed sectors of `params`. Returns
`NaN` when any Brune matrix `N` is not positive definite.
"""
function brune_log_det(spec::ProblemSpec, params::Params{T}) where {T <: Number}
    FT = float(T)
    total = zero(FT)
    for (sector_spec, sector) in zip(spec.sectors, params.sectors)
        ld = _sector_brune_log_det(spec, sector_spec, sector)
        isnan(_primal_float(ld)) && return ld
        total += ld
    end
    return total
end

# `log det N` of one sector: 0 for a formal sector or a sector without levels.
function _sector_brune_log_det(spec::ProblemSpec, sector_spec::SectorSpec, sector::SectorParams{T}) where {T <: Number}
    FT = float(T)
    (sector.observed && !isempty(sector.energies_mev)) || return zero(FT)
    shifts, slopes = level_shifts_and_slopes(spec, sector_spec, sector.energies_mev)
    r0, r1_diag = _sector_bg_arrays_for_brune(sector_spec, sector)
    _, n_mat = brune_matrices(
        sector.energies_mev,
        sector.gammas,
        shifts,
        slopes,
        sector_spec.boundary_conditions;
        r0 = r0,
        r1_diag = r1_diag,
        reference_energy_mev = sector_spec.background_reference_mev,
    )
    return FT(_cholesky_logdet_or_nan(n_mat))
end

"""Precomputed rational Brune matrices `(M, N, g_eff)` for one sector."""
struct BruneSectorState{T <: Number}
    m_mat::Matrix{T}
    n_mat::Matrix{T}
    g_eff::Matrix{T}
    decoupled::Vector{Bool}
end

function brune_sector_state(
        spec::ProblemSpec, sector_spec::SectorSpec, sector::SectorParams{T}
    ) where {T <: Number}
    n_ch, n_lvl = size(sector.gammas)
    FT = float(T)
    if n_lvl == 0
        return BruneSectorState{FT}(
            zeros(FT, 0, 0), zeros(FT, 0, 0), zeros(FT, n_ch, 0), Bool[]
        )
    end
    shifts, slopes = level_shifts_and_slopes(spec, sector_spec, sector.energies_mev)
    r0, r1_diag = _sector_bg_arrays_for_brune(sector_spec, sector)
    m_mat, n_mat = brune_matrices(
        sector.energies_mev,
        sector.gammas,
        shifts,
        slopes,
        sector_spec.boundary_conditions;
        r0 = r0,
        r1_diag = r1_diag,
        reference_energy_mev = sector_spec.background_reference_mev,
    )
    g_eff = brune_effective_amplitudes(
        sector.energies_mev,
        sector.gammas,
        shifts,
        sector_spec.boundary_conditions;
        r0 = r0,
        r1_diag = r1_diag,
        reference_energy_mev = sector_spec.background_reference_mev,
    )
    decoupled = Bool[all(iszero, view(sector.gammas, :, j)) for j in 1:n_lvl]
    return BruneSectorState{eltype(m_mat)}(m_mat, n_mat, g_eff, decoupled)
end

"""
    brune_rmatrix_response(m_mat, n_mat, g_eff, l_minus_b, energy_ex; r_bg=nothing, delta_m=nothing, decoupled=nothing)

Evaluate the reduced R-matrix response `(I - R L_0)^(-1) R` directly from Brune
matrices `(M, N, g_eff)` with one linear solve and zero eigensolves.
"""
function brune_rmatrix_response(
        m_mat::AbstractMatrix{TM},
        n_mat::AbstractMatrix{TN},
        g_eff::AbstractMatrix{TG},
        l_minus_b::AbstractVector{TL},
        energy_ex::TE;
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
        delta_m::Union{Nothing, AbstractMatrix} = nothing,
        decoupled::Union{Nothing, AbstractVector{Bool}} = nothing,
    ) where {TM <: Number, TN <: Number, TG <: Number, TL <: Number, TE <: Number}
    n_ch, n_lvl = size(g_eff)
    T = float(
        promote_type(
            real(TM), real(TN), real(TG), real(TL), real(TE),
            r_bg === nothing ? Float64 : real(eltype(r_bg)),
            delta_m === nothing ? Float64 : real(eltype(delta_m)),
        )
    )
    CT = complex(T)

    l_vec = CT.(l_minus_b)
    if r_bg === nothing
        n_lvl == 0 && return zeros(CT, n_ch, n_ch)
        x0 = nothing
        g_eff_c = Matrix{CT}(g_eff)
        dressed = g_eff_c
    else
        bg = Matrix{CT}(r_bg)
        m_bg = Matrix{CT}(I, n_ch, n_ch) .- bg .* transpose(l_vec)
        x0 = _small_solve(m_bg, bg)
        n_lvl == 0 && return x0
        g_eff_c = Matrix{CT}(g_eff)
        dressed = _small_solve(m_bg, g_eff_c)
    end

    ez = CT(energy_ex)
    D = Matrix{CT}(undef, n_lvl, n_lvl)
    @inbounds for j in 1:n_lvl, i in 1:n_lvl
        v = CT(m_mat[i, j]) - ez * CT(n_mat[i, j])
        if delta_m !== nothing
            v -= im * CT(delta_m[i, j])
        end
        D[i, j] = v
    end

    l_dressed = l_vec .* dressed
    D .-= transpose(g_eff_c) * l_dressed

    @inbounds for j in 1:n_lvl
        is_dec = decoupled === nothing ? all(iszero, view(g_eff_c, :, j)) : decoupled[j]
        if is_dec
            D[j, j] = one(CT)
        end
    end

    d_mag = Float64[_primal_float(abs(D[i, i])) for i in 1:n_lvl]
    ref_scale = max(1.0, maximum(d_mag))
    eps_ref = eps(Float64) * ref_scale
    scale = Float64[1.0 / sqrt(max(d_mag[i], eps_ref)) for i in 1:n_lvl]

    @inbounds for j in 1:n_lvl, i in 1:n_lvl
        D[i, j] *= scale[i] * scale[j]
    end
    rhs = transpose(dressed)
    rhs_scaled = Matrix{CT}(undef, n_lvl, n_ch)
    @inbounds for j in 1:n_ch, i in 1:n_lvl
        rhs_scaled[i, j] = scale[i] * rhs[i, j]
    end
    sol = _small_solve(D, rhs_scaled)
    @inbounds for j in 1:n_ch, i in 1:n_lvl
        sol[i, j] *= scale[i]
    end
    resonant = dressed * sol
    return x0 === nothing ? resonant : x0 .+ resonant
end

"""
    brune_to_formal(energies, amplitudes, shifts, slopes, boundary; r0=nothing, r1_diag=nothing, reference_energy_mev=0.0) -> (formal_e, formal_gammas, eigenvectors)

Convert observed Brune parameters into formal parameters via generalized symmetric
eigendecomposition (eager `Float64` setup path).
"""
function brune_to_formal(
        energies::AbstractVector{Float64},
        amplitudes::AbstractMatrix{Float64},
        shifts::AbstractMatrix{Float64},
        slopes::AbstractMatrix{Float64},
        boundary::AbstractVector{Float64};
        r0::Union{Nothing, AbstractMatrix{Float64}} = nothing,
        r1_diag::Union{Nothing, AbstractVector{Float64}} = nothing,
        reference_energy_mev::Float64 = 0.0,
    )
    n_ch, n_lvl = size(amplitudes)
    if n_lvl == 0
        return Float64[], zeros(Float64, n_ch, 0), zeros(Float64, 0, 0)
    end
    m_mat, n_mat = brune_matrices(
        energies, amplitudes, shifts, slopes, boundary;
        r0 = r0, r1_diag = r1_diag, reference_energy_mev = reference_energy_mev,
    )
    fac = cholesky(Symmetric(n_mat); check = false)
    if !issuccess(fac)
        return fill(NaN, n_lvl), fill(NaN, n_ch, n_lvl), fill(NaN, n_lvl, n_lvl)
    end
    L = Matrix{Float64}(fac.L)
    half = L \ m_mat
    reduced = L \ transpose(half)
    eig = eigen(Symmetric(0.5 .* (reduced .+ transpose(reduced))))
    a = transpose(L) \ eig.vectors
    g_eff = brune_effective_amplitudes(
        energies, amplitudes, shifts, boundary;
        r0 = r0, r1_diag = r1_diag, reference_energy_mev = reference_energy_mev,
    )
    return eig.values, g_eff * a, a
end

"""
    formal_params(spec::ProblemSpec, params::Params{Float64}) -> Params{Float64}

Convert all observed sectors in `params` into formal parameters.
"""
function formal_params(spec::ProblemSpec, params::Params{Float64})
    any(s -> s.observed, params.sectors) || return params
    out = Vector{SectorParams{Float64}}(undef, length(params.sectors))
    for (idx, (sector_spec, sector)) in enumerate(zip(spec.sectors, params.sectors))
        if !sector.observed
            out[idx] = sector
            continue
        end
        if isempty(sector.energies_mev)
            out[idx] = SectorParams{Float64}(
                sector.energies_mev, sector.gammas, sector.r0_triu, sector.r1_diag, false
            )
            continue
        end
        shifts, slopes = level_shifts_and_slopes(spec, sector_spec, sector.energies_mev)
        r0, r1_diag = _sector_bg_arrays_for_brune(sector_spec, sector)
        formal_e, gammas, _ = brune_to_formal(
            sector.energies_mev,
            sector.gammas,
            shifts,
            slopes,
            sector_spec.boundary_conditions;
            r0 = r0,
            r1_diag = r1_diag,
            reference_energy_mev = sector_spec.background_reference_mev,
        )
        out[idx] = SectorParams{Float64}(
            formal_e, gammas, sector.r0_triu, sector.r1_diag, false
        )
    end
    return Params{Float64}(out)
end
