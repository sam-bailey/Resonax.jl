# Parametric Chebyshev Coulomb evaluation, analytic shift slopes, and neutral Hankel recurrences.

"""
    chebyshev_basis(x::Number, n::Integer) -> Vector

Evaluate the Chebyshev polynomials `T_0(x)` through `T_{n-1}(x)` at `x`.
"""
function chebyshev_basis(x::T, n::Integer) where {T <: Number}
    m = Int(n)
    FT = float(T)
    m == 0 && return FT[]
    xf = FT(x)
    out = Vector{FT}(undef, m)
    @inbounds out[1] = one(FT)
    if m >= 2
        @inbounds out[2] = xf
        two_x = 2 * xf
        for k in 3:m
            @inbounds out[k] = two_x * out[k - 1] - out[k - 2]
        end
    end
    return out
end

function _cheb_val_and_deriv(x::T, coeffs::AbstractVector{Float64}) where {T <: Number}
    FT = float(T)
    xf = FT(x)
    n = length(coeffs)
    n == 0 && return zero(FT), zero(FT)
    t0 = one(FT)
    dt0 = zero(FT)
    val = FT(coeffs[1]) * t0
    dval = zero(FT)
    n == 1 && return val, dval

    t1 = xf
    dt1 = one(FT)
    @inbounds val += FT(coeffs[2]) * t1
    @inbounds dval += FT(coeffs[2]) * dt1
    two_x = 2 * xf
    @inbounds for k in 3:n
        tk = two_x * t1 - t0
        dtk = 2 * t1 + two_x * dt1 - dt0
        c = FT(coeffs[k])
        val += c * tk
        dval += c * dtk
        t0, t1 = t1, tk
        dt0, dt1 = dt1, dtk
    end
    return val, dval
end

function _coulomb_piece_and_coord(cexp::CoulombExpansion, e::T) where {T <: Real}
    FT = float(T)
    ef = FT(e)
    n_piece = length(cexp.lower)
    e_val = _primal_float(ef)
    root_sel = e_val >= 0.0 ? sqrt(max(e_val, _ROOT_FLOOR_MEV)) : -sqrt(max(-e_val, _ROOT_FLOOR_MEV))
    k = clamp(searchsortedlast(cexp.lower, root_sel), 1, n_piece)
    lo = cexp.lower[k]
    hi = cexp.upper[k]
    is_bridge = lo < 0.0 && hi > 0.0

    if is_bridge
        e_lo = -lo * lo
        e_hi = hi * hi
        inside = e_lo < e_val < e_hi
        e_clip = clamp(ef, FT(e_lo), FT(e_hi))
        x = (2 * e_clip - FT(e_lo + e_hi)) / FT(e_hi - e_lo)
        dx_de = inside ? FT(2.0 / (e_hi - e_lo)) : zero(FT)
        return k, x, dx_de
    end

    abs_safe = e_val >= 0.0 ? max(ef, FT(_ROOT_FLOOR_MEV)) : max(-ef, FT(_ROOT_FLOOR_MEV))
    r_mag = sqrt(abs_safe)
    root_e = e_val >= 0.0 ? r_mag : -r_mag
    root_val = _primal_float(root_e)
    inside = abs(e_val) >= _ROOT_FLOOR_MEV && (lo < root_val < hi)
    root_clip = clamp(root_e, FT(lo), FT(hi))
    x = (2 * root_clip - FT(lo + hi)) / FT(hi - lo)
    dx_de = inside ? inv(FT(hi - lo) * r_mag) : zero(FT)
    return k, x, dx_de
end

function _evaluate_coulomb_point(cexp::CoulombExpansion, e::T) where {T <: Real}
    FT = float(T)
    k, x, _ = _coulomb_piece_and_coord(cexp, e)
    n_ell = size(cexp.coefficients, 3)
    open_flag = cexp.is_open[k]

    p = Vector{FT}(undef, n_ell)
    s = Vector{FT}(undef, n_ell)
    cphi = Vector{FT}(undef, n_ell)
    sphi = Vector{FT}(undef, n_ell)

    @inbounds for ell in 1:n_ell
        log_p = _chebval_scalar(x, view(cexp.coefficients, :, 1, ell, k))
        s_val = _chebval_scalar(x, view(cexp.coefficients, :, 2, ell, k))
        phi_raw = _chebval_scalar(x, view(cexp.coefficients, :, 3, ell, k))
        if open_flag == 0.0
            p[ell] = zero(FT)
            cphi[ell] = one(FT)
            sphi[ell] = zero(FT)
        else
            p[ell] = open_flag * exp(log_p)
            cphi[ell] = cos(phi_raw)
            sphi[ell] = sin(phi_raw)
        end
        s[ell] = s_val
    end
    return p, s, cphi, sphi
end

"""
    evaluate_coulomb_expansion(cexp::CoulombExpansion, energy_mev) -> (P, S, cos_phi, sin_phi)

Evaluate `(P_ell, S_ell, cos phi_ell, sin phi_ell)` at scalar or array
centre-of-mass energy `energy_mev` (relative to the pair threshold).
"""
function evaluate_coulomb_expansion(cexp::CoulombExpansion, energy_mev::Real)
    return _evaluate_coulomb_point(cexp, energy_mev)
end

function evaluate_coulomb_expansion(cexp::CoulombExpansion, energies_mev::AbstractArray{T}) where {T <: Real}
    FT = float(T)
    n_ell = size(cexp.coefficients, 3)
    sz = size(energies_mev)
    p = Array{FT}(undef, n_ell, sz...)
    s = Array{FT}(undef, n_ell, sz...)
    cphi = Array{FT}(undef, n_ell, sz...)
    sphi = Array{FT}(undef, n_ell, sz...)

    lin = LinearIndices(energies_mev)
    @inbounds for idx in eachindex(energies_mev)
        pv, sv, cv, svp = _evaluate_coulomb_point(cexp, energies_mev[idx])
        j = lin[idx]
        for ell in 1:n_ell
            p[ell, j] = pv[ell]
            s[ell, j] = sv[ell]
            cphi[ell, j] = cv[ell]
            sphi[ell, j] = svp[ell]
        end
    end
    return p, s, cphi, sphi
end

"""
    evaluate_coulomb_shift_and_slope(cexp::CoulombExpansion, energy_mev::Real, ell::Integer) -> (S, dS_dE)

Evaluate shift function `S_ell` and energy derivative `dS_ell / dE` at `energy_mev`.
"""
function evaluate_coulomb_shift_and_slope(cexp::CoulombExpansion, energy_mev::Real, ell::Integer)
    l = _validate_ell(ell)
    k, x, dx_de = _coulomb_piece_and_coord(cexp, energy_mev)
    s_val, ds_dx = _cheb_val_and_deriv(x, view(cexp.coefficients, :, 2, l + 1, k))
    return s_val, ds_dx * dx_de
end

"""
    coulomb_relative_phase(eta, ell::Integer) -> Number

Compute the relative Coulomb phase shift `omega_ell(eta) = sum_{s=1}^ell atan(eta / s)`.
"""
function coulomb_relative_phase(eta::T, ell::Integer) where {T <: Number}
    l = _validate_ell(ell)
    FT = float(T)
    l == 0 && return zero(FT)
    ef = FT(eta)
    acc = zero(FT)
    for s in 1:l
        acc += atan(ef / s)
    end
    return acc
end

"""
    neutral_pair_coulomb(energy, ref_real, threshold_mev, reduced_mass_mev, radius_fm, n_ell) -> (S, P, amp, pot, amp_mirror, pot_mirror)

Compute holomorphic neutral-pair quantities `(S, P, amp, pot)` via spherical Hankel recurrences.
"""
function neutral_pair_coulomb(
        energy::TE,
        ref_real::Real,
        threshold_mev::Float64,
        reduced_mass_mev::Float64,
        radius_fm::Float64,
        n_ell::Int,
    ) where {TE <: Number}
    CT = complex(float(TE))
    ez = CT(energy)
    is_open = _primal_float(ref_real) >= threshold_mev
    own = ez - threshold_mev

    s = Vector{CT}(undef, n_ell)
    p = zeros(CT, n_ell)
    amp = zeros(CT, n_ell)
    pot = zeros(CT, n_ell)
    amp_m = zeros(CT, n_ell)
    pot_m = zeros(CT, n_ell)

    if is_open
        rho = sqrt(2.0 * reduced_mass_mev * own) * radius_fm / HBAR_C_MEV_FM
        nonzero = abs(_primal_float(rho)) > 1.0e-30
        safe_rho = nonzero ? rho : one(CT)

        lp = Vector{CT}(undef, n_ell)
        lm = Vector{CT}(undef, n_ell)
        hp = Vector{CT}(undef, n_ell)
        hm = Vector{CT}(undef, n_ell)
        lp[1] = im * rho
        lm[1] = -im * rho
        hp[1] = exp(im * rho)
        hm[1] = exp(-im * rho)
        @inbounds for j in 1:(n_ell - 1)
            lp_prev = lp[j]
            lm_prev = lm[j]
            hp[j + 1] = ((j - lp_prev) / safe_rho) * hp[j]
            hm[j + 1] = ((j - lm_prev) / safe_rho) * hm[j]
            lp[j + 1] = (rho * rho) / (j - lp_prev) - j
            lm[j + 1] = (rho * rho) / (j - lm_prev) - j
        end

        sqrt_rho = sqrt(safe_rho)
        @inbounds for k in 1:n_ell
            s[k] = 0.5 * (lp[k] + lm[k])
            p[k] = (-0.5im) * (lp[k] - lm[k])
            if nonzero
                amp[k] = sqrt_rho / hp[k]
                pot[k] = 1.0 - hm[k] / hp[k]
                amp_m[k] = conj(sqrt_rho / hm[k])
                pot_m[k] = conj(1.0 - hp[k] / hm[k])
            end
        end
    else
        rho_c = sqrt(2.0 * reduced_mass_mev * (-own)) * radius_fm / HBAR_C_MEV_FM
        s[1] = -rho_c
        @inbounds for j in 1:(n_ell - 1)
            s[j + 1] = -(rho_c * rho_c) / (j - s[j]) - j
        end
    end

    return s, p, amp, pot, amp_m, pot_m
end
