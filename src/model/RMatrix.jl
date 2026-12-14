# Parametric R-matrix routes (level and channel space) plus Daleckii-Krein background smoothness.

const _BARE_ENERGY_GUARD = 1.0e-7

"""
    select_rmatrix_route(n_channels::Integer, n_levels::Integer) -> Symbol

Choose `:level` when `n_levels <= n_channels`, or `:channel` when `n_channels < n_levels`.
"""
function select_rmatrix_route(n_channels::Integer, n_levels::Integer)
    (n_channels isa Bool || n_levels isa Bool) &&
        throw(TypeError(:select_rmatrix_route, Integer, n_channels isa Bool ? n_channels : n_levels))
    nc = Int(n_channels)
    nl = Int(n_levels)
    nc > 0 || throw(ArgumentError("n_channels must be positive"))
    nl >= 0 || throw(ArgumentError("n_levels must be non-negative"))
    return nl <= nc ? :level : :channel
end

"""
    unpack_r0(r0_triu::AbstractVector, n_channels::Integer) -> Matrix

Unpack the packed upper triangle `r0_triu` into a symmetric `(n_channels, n_channels)` matrix.
"""
unpack_r0(r0_triu::AbstractVector, n_channels::Integer) =
    _unpack_r0_generic(r0_triu, Int(n_channels))

"""
    sector_background(sector_spec::SectorSpec, sector_params::SectorParams, energy_ex_mev) -> (r_bg, r_bg_slope)

Evaluate `(R_bg(E), dR_bg/dE)` at excitation energy `energy_ex_mev`, or `(nothing, nothing)`.
"""
function sector_background(
        sector_spec::SectorSpec, sector_params::SectorParams{T}, energy_ex_mev::TE
    ) where {T <: Number, TE <: Number}
    sector_spec.has_background || return nothing, nothing
    n_ch = length(sector_spec.ells)
    r0 = _unpack_r0_generic(sector_params.r0_triu, n_ch)
    sector_spec.has_background_slope || return r0, nothing

    PT = promote_type(float(T), float(TE))
    r1 = Diagonal(PT.(sector_params.r1_diag))
    de = PT(energy_ex_mev) - PT(sector_spec.background_reference_mev)
    r_bg = Matrix{PT}(r0) .+ de .* Matrix{PT}(r1)
    return r_bg, Matrix{PT}(r1)
end

function _validate_rmatrix_inputs(
        level_energies_mev::AbstractVector,
        reduced_width_amplitudes::AbstractMatrix,
        l_minus_b::AbstractVector,
        r_bg::Union{Nothing, AbstractMatrix},
    )
    n_ch, n_lvl = size(reduced_width_amplitudes)
    n_ch > 0 || throw(ArgumentError("sector must contain at least one channel"))
    length(level_energies_mev) == n_lvl ||
        throw(ArgumentError("level energies and reduced-width level axis disagree"))
    length(l_minus_b) == n_ch ||
        throw(ArgumentError("boundary values and reduced-width channel axis disagree"))
    return if r_bg !== nothing && size(r_bg) != (n_ch, n_ch)
        throw(ArgumentError("r_bg must have shape (n_channels, n_channels)"))
    end
end

function _equilibrate_solve(D::AbstractMatrix{CT}, rhs::AbstractMatrix{CT}) where {CT <: Number}
    n = size(D, 1)
    d_mag = Float64[_primal_float(abs(D[i, i])) for i in 1:n]
    ref = max(1.0, maximum(d_mag))
    eps_ref = eps(Float64) * ref
    scale = Float64[1.0 / sqrt(max(d_mag[i], eps_ref)) for i in 1:n]

    eq = copy(D)
    @inbounds for j in 1:n, i in 1:n
        eq[i, j] *= scale[i] * scale[j]
    end
    rhs_eq = copy(rhs)
    @inbounds for j in 1:size(rhs_eq, 2), i in 1:n
        rhs_eq[i, j] *= scale[i]
    end
    sol = _small_solve(eq, rhs_eq)
    @inbounds for j in 1:size(sol, 2), i in 1:n
        sol[i, j] *= scale[i]
    end
    return sol
end

"""
    level_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev; r_bg=nothing)

Evaluate `(I - R L)^(-1) R` through the equilibrated level-space solve.
"""
function level_matrix_route(
        level_energies_mev::AbstractVector{TE},
        reduced_width_amplitudes::AbstractMatrix{TW},
        l_minus_b::AbstractVector{TL},
        energy_mev::TZ,
        r_bg::Union{Nothing, AbstractMatrix},
    ) where {TE <: Number, TW <: Number, TL <: Number, TZ <: Number}
    _validate_rmatrix_inputs(level_energies_mev, reduced_width_amplitudes, l_minus_b, r_bg)
    n_ch, n_lvl = size(reduced_width_amplitudes)
    T = float(
        promote_type(
            real(TE), real(TW), real(TL), real(TZ),
            r_bg === nothing ? Float64 : real(eltype(r_bg)),
        )
    )
    CT = complex(T)

    energies = CT.(level_energies_mev)
    widths = Matrix{CT}(reduced_width_amplitudes)
    boundary = CT.(l_minus_b)
    energy = CT(energy_mev)

    x0 = nothing
    if r_bg === nothing
        n_lvl == 0 && return zeros(CT, n_ch, n_ch)
        dressed = widths
    else
        bg = Matrix{CT}(r_bg)
        m = Matrix{CT}(I, n_ch, n_ch) .- bg .* transpose(boundary)
        x0 = _small_solve(m, bg)
        n_lvl == 0 && return x0
        dressed = _small_solve(m, widths)
    end

    inv_a = -(transpose(widths) * (boundary .* dressed))
    @inbounds for j in 1:n_lvl
        decoupled = all(iszero, view(widths, :, j))
        inv_a[j, j] += decoupled ? one(CT) : (energies[j] - energy)
    end
    sol = _equilibrate_solve(inv_a, Matrix{CT}(transpose(dressed)))
    resonant = dressed * sol
    return x0 === nothing ? resonant : x0 .+ resonant
end

level_matrix_route(
    level_energies_mev::AbstractVector,
    reduced_width_amplitudes::AbstractMatrix,
    l_minus_b::AbstractVector,
    energy_mev::Number;
    r_bg::Union{Nothing, AbstractMatrix} = nothing,
) = level_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev, r_bg)

"""
    channel_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev; r_bg=nothing)

Evaluate `(I - R L)^(-1) R` through rank-one Thomas updates without `1 / (e - E)`.
"""
function channel_matrix_route(
        level_energies_mev::AbstractVector{TE},
        reduced_width_amplitudes::AbstractMatrix{TW},
        l_minus_b::AbstractVector{TL},
        energy_mev::TZ,
        r_bg::Union{Nothing, AbstractMatrix},
    ) where {TE <: Number, TW <: Number, TL <: Number, TZ <: Number}
    _validate_rmatrix_inputs(level_energies_mev, reduced_width_amplitudes, l_minus_b, r_bg)
    n_ch, n_lvl = size(reduced_width_amplitudes)
    T = float(
        promote_type(
            real(TE), real(TW), real(TL), real(TZ),
            r_bg === nothing ? Float64 : real(eltype(r_bg)),
        )
    )
    CT = complex(T)

    energies = CT.(level_energies_mev)
    widths = Matrix{CT}(reduced_width_amplitudes)
    boundary = CT.(l_minus_b)
    energy = CT(energy_mev)

    resp = if r_bg === nothing
        zeros(CT, n_ch, n_ch)
    else
        bg = Matrix{CT}(r_bg)
        m = Matrix{CT}(I, n_ch, n_ch) .- bg .* transpose(boundary)
        _small_solve(m, bg)
    end
    n_lvl == 0 && return resp

    dressed = Vector{CT}(undef, n_ch)
    bw = Vector{CT}(undef, n_ch)
    @inbounds for l in 1:n_lvl
        w = view(widths, :, l)
        any(x -> !iszero(x), w) || continue
        for c in 1:n_ch
            bw[c] = boundary[c] * w[c]
        end
        mul!(dressed, resp, bw)
        for c in 1:n_ch
            dressed[c] += w[c]
        end
        denom = energies[l] - energy
        for c in 1:n_ch
            denom -= w[c] * boundary[c] * dressed[c]
        end
        inv_den = inv(denom)
        for j in 1:n_ch, i in 1:n_ch
            resp[i, j] += dressed[i] * dressed[j] * inv_den
        end
    end
    return resp
end

channel_matrix_route(
    level_energies_mev::AbstractVector,
    reduced_width_amplitudes::AbstractMatrix,
    l_minus_b::AbstractVector,
    energy_mev::Number;
    r_bg::Union{Nothing, AbstractMatrix} = nothing,
) = channel_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev, r_bg)

"""
    reduced_rmatrix_response(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev; r_bg=nothing)

Select the smaller dimension and evaluate `(I - R L)^(-1) R`.
"""
function reduced_rmatrix_response(
        level_energies_mev::AbstractVector,
        reduced_width_amplitudes::AbstractMatrix,
        l_minus_b::AbstractVector,
        energy_mev::Number;
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
    )
    n_ch, n_lvl = size(reduced_width_amplitudes)
    if select_rmatrix_route(n_ch, n_lvl) === :level
        return level_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev, r_bg)
    end
    return channel_matrix_route(level_energies_mev, reduced_width_amplitudes, l_minus_b, energy_mev, r_bg)
end

"""
    level_determinant_slope(level_energies_mev, reduced_width_amplitudes, l_minus_b, l_slope, energy_mev; r_bg=nothing, r_bg_slope=nothing)

Compute `d/dE log det(prod(e - E) (I - R L))` using a level-space solve.
"""
function level_determinant_slope(
        level_energies_mev::AbstractVector{TE},
        reduced_width_amplitudes::AbstractMatrix{TW},
        l_minus_b::AbstractVector{TL},
        l_slope::AbstractVector{TS},
        energy_mev::TZ;
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
        r_bg_slope::Union{Nothing, AbstractMatrix} = nothing,
    ) where {TE <: Number, TW <: Number, TL <: Number, TS <: Number, TZ <: Number}
    _validate_rmatrix_inputs(level_energies_mev, reduced_width_amplitudes, l_minus_b, r_bg)
    n_ch, n_lvl = size(reduced_width_amplitudes)
    length(l_slope) == n_ch || throw(ArgumentError("l_slope length mismatch"))
    T = float(
        promote_type(
            real(TE), real(TW), real(TL), real(TS), real(TZ),
            r_bg === nothing ? Float64 : real(eltype(r_bg)),
            r_bg_slope === nothing ? Float64 : real(eltype(r_bg_slope)),
        )
    )
    CT = complex(T)

    energies = CT.(level_energies_mev)
    widths = Matrix{CT}(reduced_width_amplitudes)
    boundary = CT.(l_minus_b)
    slope = CT.(l_slope)
    energy = CT(energy_mev)

    if r_bg === nothing
        n_lvl == 0 && return zero(CT)
        mat = -(transpose(widths) * (boundary .* widths))
        mat_slope = -(transpose(widths) * (slope .* widths))
        @inbounds for j in 1:n_lvl
            mat[j, j] += energies[j] - energy
            mat_slope[j, j] -= one(CT)
        end
        return tr(_small_solve(mat, mat_slope))
    end

    bg = Matrix{CT}(r_bg)
    m = Matrix{CT}(I, n_ch, n_ch) .- bg .* transpose(boundary)
    m_slope = -(bg .* transpose(slope))
    bg_slope = r_bg_slope === nothing ? nothing : Matrix{CT}(r_bg_slope)
    if bg_slope !== nothing
        m_slope .-= bg_slope .* transpose(boundary)
    end
    bg_term = tr(_small_solve(m, m_slope))
    n_lvl == 0 && return bg_term

    dressed = _small_solve(m, widths)
    mat = -(transpose(widths) * (boundary .* dressed))
    eff_slope = transpose(dressed) * (slope .* dressed)
    if bg_slope !== nothing
        l_dressed = boundary .* dressed
        eff_slope .+= transpose(l_dressed) * (bg_slope * l_dressed)
    end
    mat_slope = -eff_slope
    @inbounds for j in 1:n_lvl
        mat[j, j] += energies[j] - energy
        mat_slope[j, j] -= one(CT)
    end
    return bg_term + tr(_small_solve(mat, mat_slope))
end

"""
    channel_determinant_slope(level_energies_mev, reduced_width_amplitudes, l_minus_b, l_slope, energy_mev; r_bg=nothing, r_bg_slope=nothing)

Compute `d/dE log det(prod(e - E) (I - R L))` using a channel-space solve.
"""
function channel_determinant_slope(
        level_energies_mev::AbstractVector{TE},
        reduced_width_amplitudes::AbstractMatrix{TW},
        l_minus_b::AbstractVector{TL},
        l_slope::AbstractVector{TS},
        energy_mev::TZ;
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
        r_bg_slope::Union{Nothing, AbstractMatrix} = nothing,
    ) where {TE <: Number, TW <: Number, TL <: Number, TS <: Number, TZ <: Number}
    _validate_rmatrix_inputs(level_energies_mev, reduced_width_amplitudes, l_minus_b, r_bg)
    n_ch, n_lvl = size(reduced_width_amplitudes)
    length(l_slope) == n_ch || throw(ArgumentError("l_slope length mismatch"))
    T = float(
        promote_type(
            real(TE), real(TW), real(TL), real(TS), real(TZ),
            r_bg === nothing ? Float64 : real(eltype(r_bg)),
            r_bg_slope === nothing ? Float64 : real(eltype(r_bg_slope)),
        )
    )
    CT = complex(T)

    energies = CT.(level_energies_mev)
    widths = Matrix{CT}(reduced_width_amplitudes)
    boundary = CT.(l_minus_b)
    slope = CT.(l_slope)
    energy = CT(energy_mev)
    bg_slope = r_bg_slope === nothing ? nothing : Matrix{CT}(r_bg_slope)

    if n_lvl == 0
        r_bg === nothing && return zero(CT)
        bg = Matrix{CT}(r_bg)
        mat = Matrix{CT}(I, n_ch, n_ch) .- bg .* transpose(boundary)
        mat_slope = -(bg .* transpose(slope))
        if bg_slope !== nothing
            mat_slope .-= bg_slope .* transpose(boundary)
        end
        return tr(_small_solve(mat, mat_slope))
    end

    eps_f = eps(Float64)
    nearest = 1
    best_ratio = Inf
    best_guard = 0.0
    @inbounds for j in 1:n_lvl
        coupling = _primal_float(abs(sum(widths[c, j]^2 * boundary[c] for c in 1:n_ch)))
        guard_j = max(_BARE_ENERGY_GUARD * coupling, eps_f * max(1.0, _primal_float(abs(energies[j]))))
        ratio = _primal_float(abs(energies[j] - energy)) / guard_j
        if ratio < best_ratio
            best_ratio = ratio
            nearest = j
            best_guard = guard_j
        end
    end
    if best_ratio < 1.0
        energy = energies[nearest] - im * CT(best_guard)
    end

    inv_e = [inv(energies[j] - energy) for j in 1:n_lvl]
    inv_e2 = [v * v for v in inv_e]
    r = (widths .* transpose(inv_e)) * transpose(widths)
    r_slope = (widths .* transpose(inv_e2)) * transpose(widths)
    if r_bg !== nothing
        r .+= CT.(r_bg)
    end
    if bg_slope !== nothing
        r_slope .+= bg_slope
    end
    mat = Matrix{CT}(I, n_ch, n_ch) .- r .* transpose(boundary)
    mat_slope = -(r_slope .* transpose(boundary) .+ r .* transpose(slope))
    return -sum(inv_e) + tr(_small_solve(mat, mat_slope))
end

"""
    log_determinant_slope(level_energies_mev, reduced_width_amplitudes, l_minus_b, l_slope, energy_mev; r_bg=nothing, r_bg_slope=nothing)

Compute `d/dE log det A^(-1)` via the smaller sector route.
"""
function log_determinant_slope(
        level_energies_mev::AbstractVector,
        reduced_width_amplitudes::AbstractMatrix,
        l_minus_b::AbstractVector,
        l_slope::AbstractVector,
        energy_mev::Number;
        r_bg::Union{Nothing, AbstractMatrix} = nothing,
        r_bg_slope::Union{Nothing, AbstractMatrix} = nothing,
    )
    n_ch, n_lvl = size(reduced_width_amplitudes)
    if select_rmatrix_route(n_ch, n_lvl) === :level
        return level_determinant_slope(
            level_energies_mev, reduced_width_amplitudes, l_minus_b, l_slope, energy_mev;
            r_bg = r_bg, r_bg_slope = r_bg_slope,
        )
    end
    return channel_determinant_slope(
        level_energies_mev, reduced_width_amplitudes, l_minus_b, l_slope, energy_mev;
        r_bg = r_bg, r_bg_slope = r_bg_slope,
    )
end

# --- Daleckii-Krein C^2 smoothness spectral penalty -------------------------

@inline function _psi_parts(s::Float64, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol)
    if kind === :cubic
        inv_dh = 1.0 / (r_hard - r_soft)
        ex = max(s - r_soft, 0.0) * inv_dh
        return ex^3, 3.0 * inv_dh * ex^2, 6.0 * (inv_dh^2) * ex
    end
    inv_dw = 1.0 / (r_wall - r_hard)
    u_min = 1.0e-12
    u_raw = (r_wall - s) * inv_dw
    u = clamp(u_raw, u_min, 1.0)
    if s <= r_hard
        return 0.0, 0.0, 0.0
    end
    pw = -log(u) + u - 1.0 - 0.5 * (u - 1.0)^2
    if u_raw <= u_min
        return pw, 0.0, 0.0
    end
    dpw_du = -((1.0 - u)^2) / u
    d2pw_du2 = (1.0 - u^2) / (u^2)
    return pw, -inv_dw * dpw_du, (inv_dw^2) * d2pw_du2
end

@inline function _phi(lam::Float64, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol)
    s = sqrt(max(lam, 0.0) + 1.0e-24)
    return _psi_parts(s, r_soft, r_hard, r_wall, kind)[1]
end

@inline function _dphi(lam::Float64, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol)
    lam <= 0.0 && return 0.0
    s = sqrt(lam + 1.0e-24)
    _, d1, _ = _psi_parts(s, r_soft, r_hard, r_wall, kind)
    return d1 / (2.0 * s)
end

@inline function _ddphi(lam::Float64, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol)
    lam <= 0.0 && return 0.0
    s = sqrt(lam + 1.0e-24)
    _, d1, d2 = _psi_parts(s, r_soft, r_hard, r_wall, kind)
    return (d2 * s - d1) / (4.0 * s^3)
end

function _spectral_grad(
        G::AbstractMatrix{ComplexF64}, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol
    )
    n = size(G, 1)
    n == 0 && return zeros(ComplexF64, 0, 0)
    G_sym = 0.5 .* (G .+ G')
    eig = eigen(Hermitian(Matrix{ComplexF64}(G_sym)))
    dw = Float64[_dphi(lam, r_soft, r_hard, r_wall, kind) for lam in eig.values]
    out = eig.vectors * (dw .* eig.vectors')
    return 0.5 .* (out .+ out')
end

function _spectral_grad(
        G::AbstractMatrix{Complex{ForwardDiff.Dual{Tag, Float64, P}}},
        r_soft::Float64,
        r_hard::Float64,
        r_wall::Float64,
        kind::Symbol,
    ) where {Tag, P}
    n = size(G, 1)
    DT = ForwardDiff.Dual{Tag, Float64, P}
    n == 0 && return zeros(Complex{DT}, 0, 0)

    G0 = Matrix{ComplexF64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        v = G[i, j]
        G0[i, j] = ComplexF64(ForwardDiff.value(real(v)), ForwardDiff.value(imag(v)))
    end
    eig = eigen(Hermitian(0.5 .* (G0 .+ G0')))
    w = eig.values
    V = eig.vectors
    dw = Float64[_dphi(lam, r_soft, r_hard, r_wall, kind) for lam in w]
    out0 = 0.5 .* (V * (dw .* V') .+ (V * (dw .* V'))')

    DD = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        diff = w[i] - w[j]
        scale = max(1.0, abs(w[i]), abs(w[j]))
        if abs(diff) <= 1.0e-6 * scale
            DD[i, j] = _ddphi(0.5 * (w[i] + w[j]), r_soft, r_hard, r_wall, kind)
        else
            DD[i, j] = (dw[i] - dw[j]) / diff
        end
    end

    douts = Vector{Matrix{ComplexF64}}(undef, P)
    Gp = Matrix{ComplexF64}(undef, n, n)
    for p in 1:P
        @inbounds for j in 1:n, i in 1:n
            v = G[i, j]
            Gp[i, j] = ComplexF64(ForwardDiff.partials(real(v), p), ForwardDiff.partials(imag(v), p))
        end
        Gp_sym = 0.5 .* (Gp .+ Gp')
        H_p = V' * Gp_sym * V
        tmp = V * (DD .* H_p) * V'
        douts[p] = 0.5 .* (tmp .+ tmp')
    end

    out = Matrix{Complex{DT}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        re_p = ForwardDiff.Partials{P, Float64}(ntuple(p -> real(douts[p][i, j]), Val(P)))
        im_p = ForwardDiff.Partials{P, Float64}(ntuple(p -> imag(douts[p][i, j]), Val(P)))
        out[i, j] = Complex{DT}(DT(real(out0[i, j]), re_p), DT(imag(out0[i, j]), im_p))
    end
    return out
end

function _spectral_sum(
        G::AbstractMatrix{ComplexF64}, r_soft::Float64, r_hard::Float64, r_wall::Float64, kind::Symbol
    )
    isempty(G) && return 0.0
    w = eigvals(Hermitian(0.5 .* (G .+ G')))
    acc = 0.0
    @inbounds for lam in w
        acc += _phi(lam, r_soft, r_hard, r_wall, kind)
    end
    return acc
end

function _spectral_sum(
        G::AbstractMatrix{Complex{ForwardDiff.Dual{Tag, V, P}}},
        r_soft::Float64,
        r_hard::Float64,
        r_wall::Float64,
        kind::Symbol,
    ) where {Tag, V, P}
    n = size(G, 1)
    n == 0 && return zero(ForwardDiff.Dual{Tag, V, P})
    G0 = Matrix{Complex{V}}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        z = G[i, j]
        G0[i, j] = Complex{V}(ForwardDiff.value(real(z)), ForwardDiff.value(imag(z)))
    end
    val0 = _spectral_sum(G0, r_soft, r_hard, r_wall, kind)
    grad0 = _spectral_grad(G0, r_soft, r_hard, r_wall, kind)

    dvals = ntuple(Val(P)) do p
        acc = zero(V)
        @inbounds for j in 1:n, i in 1:n
            z = G[i, j]
            g = grad0[i, j]
            acc += real(g) * ForwardDiff.partials(real(z), p) + imag(g) * ForwardDiff.partials(imag(z), p)
        end
        acc
    end
    return ForwardDiff.Dual{Tag, V, P}(val0, ForwardDiff.Partials{P, V}(dvals))
end

"""
    background_smoothness_penalty(spec, params, smoothness_specs, smoothness_arrays, weight) -> (penalty, valid)

Compute the gauge-invariant smooth-background penalty and validity flag.
"""
function background_smoothness_penalty(
        spec::ProblemSpec,
        params::Params{T},
        smoothness_specs::AbstractVector{SectorSmoothnessSpec},
        smoothness_arrays::AbstractVector{SectorSmoothnessArrays},
        weight::Real,
    ) where {T <: Number}
    WT = float(promote_type(T, typeof(weight)))
    penalty = zero(WT)
    valid = true
    isempty(smoothness_specs) && return penalty, valid

    w_val = WT(weight)
    wall_weight = max(WT(10.0), WT(0.1) * w_val)
    CT = complex(WT)

    for (sm_spec, sm_arr) in zip(smoothness_specs, smoothness_arrays)
        sector_spec = spec.sectors[sm_spec.sector_index]
        sector_params = params.sectors[sm_spec.sector_index]
        n_c = length(sector_spec.ells)
        r0_full = _unpack_r0_generic(sector_params.r0_triu, n_c)

        ch_idx = sm_spec.channel_indices
        if !isempty(ch_idx) && length(ch_idx) < n_c
            r0 = r0_full[ch_idx, ch_idx]
            n_bg = length(ch_idx)
            r1_src = sector_spec.has_background_slope ? sector_params.r1_diag[ch_idx] : nothing
        else
            r0 = r0_full
            n_bg = n_c
            r1_src = sector_spec.has_background_slope ? sector_params.r1_diag : nothing
        end

        e_ex = sm_arr.energies_ex_mev
        l_minus_b = sm_arr.l_minus_b
        dl_de = sm_arr.dl_de
        n_grid = length(e_ex)

        prev_sign = 0.0 + 0.0im
        r1_diag_vec = r1_src === nothing ? nothing : WT.(r1_src)
        r_bg = Matrix{WT}(undef, n_bg, n_bg)
        m_mat = Matrix{CT}(undef, n_bg, n_bg)
        dm_mat = Matrix{CT}(undef, n_bg, n_bg)
        m_primal = Matrix{ComplexF64}(undef, n_bg, n_bg)

        for k in 1:n_grid
            if r1_diag_vec === nothing
                copyto!(r_bg, r0)
            else
                de = e_ex[k] - sector_spec.background_reference_mev
                @inbounds for j in 1:n_bg, i in 1:n_bg
                    r_bg[i, j] = WT(r0[i, j]) + (i == j ? de * r1_diag_vec[i] : zero(WT))
                end
            end

            @inbounds for j in 1:n_bg
                lb_j = CT(l_minus_b[k, j])
                dl_j = CT(dl_de[k, j])
                r1_j = r1_diag_vec === nothing ? zero(WT) : r1_diag_vec[j]
                for i in 1:n_bg
                    rb_ij = CT(r_bg[i, j])
                    m_ij = (i == j ? one(CT) : zero(CT)) - rb_ij * lb_j
                    dm_ij = -rb_ij * dl_j - (i == j && r1_diag_vec !== nothing ? CT(r1_j) * lb_j : zero(CT))
                    m_mat[i, j] = m_ij
                    dm_mat[i, j] = dm_ij
                    m_primal[i, j] = _primal_float(m_ij)
                end
            end

            _, sign_k = logabsdet(m_primal)
            if k > 1
                phase_step = abs(angle(sign_k * conj(prev_sign)))
                if !(phase_step < sm_spec.phase_step_max)
                    valid = false
                end
            end
            prev_sign = sign_k

            j_mat = _small_solve(m_mat, dm_mat)
            gram = j_mat' * j_mat
            gram_sym = 0.5 .* (gram .+ gram')

            gram_primal = Matrix{ComplexF64}(undef, n_bg, n_bg)
            @inbounds for j in 1:n_bg, i in 1:n_bg
                gram_primal[i, j] = _primal_float(gram_sym[i, j])
            end
            # A non-finite matrix makes the point invalid. Its spectral sums are not
            # defined (`eigvals` rejects it), and the caller does not use the penalty
            # of an invalid point.
            if !all(isfinite, gram_primal)
                valid = false
                continue
            end
            lam_ng = eigvals(Hermitian(0.5 .* (gram_primal .+ gram_primal')))
            for lam in lam_ng
                sv = sqrt(max(lam, 0.0) + 1.0e-24)
                if !(isfinite(sv) && sv < sm_spec.r_wall)
                    valid = false
                end
            end

            c_val = _spectral_sum(gram_sym, sm_spec.r_soft, sm_spec.r_hard, sm_spec.r_wall, :cubic)
            w_sum = _spectral_sum(gram_sym, sm_spec.r_soft, sm_spec.r_hard, sm_spec.r_wall, :wall)
            penalty += w_val * c_val + wall_weight * w_sum
        end
    end
    return penalty, valid
end
