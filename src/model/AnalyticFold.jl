# Contour-subtracted analytic resolution fold, rational Brune continuation,
# Ehrlich-Aberth pole search, and winding-number self-diagnostics.

const _N_POLE_ITERATIONS = 40
const _N_BRUNE_BISECT = 14
const _POLE_TOLERANCE = 1.0e-6
const _POLE_ROUNDINGS = 8.0
const _CLUSTER_FRACTION = 0.1
const _RADIUS_FRACTION = 0.25
const _WIDTH_FLOOR_MEV = 1.0e-10

struct _CoulombValues{CT <: Number}
    shift::Matrix{CT}
    penetrability::Matrix{CT}
    amplitude::Matrix{CT}
    potential::Matrix{CT}
    amplitude_mirror::Matrix{CT}
    potential_mirror::Matrix{CT}
end

struct _Circles
    centre::Vector{ComplexF64}
    radius::Vector{Float64}
    weight::Vector{Float64}
end

struct _BroadenedState{T <: Number}
    formal_primal::Params{Float64}
    half_widths::Vector{Vector{Float64}}
    shifted_energies::Vector{Vector{Complex{T}}}
    brune_states::Vector{Union{Nothing, BruneSectorState}}
    delta_m::Vector{Union{Nothing, Matrix{Float64}}}
end

function _fold_scaled(lo::Float64, hi::Float64, z::Number)
    return (2.0 * z - (lo + hi)) / (hi - lo)
end

function _bernstein_complex(x::ComplexF64)
    root = sqrt(x - 1.0) * sqrt(x + 1.0)
    return max(abs(x + root), abs(x - root))
end

# --- Complex Coulomb continuation and analytic slopes -----------------------

function _eval_coulomb_single(fold::AnalyticFold, energy::ComplexF64, ref_real::Float64)
    n_pair = length(fold.thresholds_mev)
    if fold.piecewise_coulomb === nothing
        n_ell = size(fold.coulomb_coefficients, 3)
        shift = Matrix{ComplexF64}(undef, n_pair, n_ell)
        p_val = Matrix{ComplexF64}(undef, n_pair, n_ell)
        amp = Matrix{ComplexF64}(undef, n_pair, n_ell)
        pot = Matrix{ComplexF64}(undef, n_pair, n_ell)
        amp_m = Matrix{ComplexF64}(undef, n_pair, n_ell)
        pot_m = Matrix{ComplexF64}(undef, n_pair, n_ell)

        @inbounds for p in 1:n_pair
            sign_v = fold.open_pairs[p] > 0.0 ? 1.0 : -1.0
            is_open = fold.open_pairs[p]
            lo = fold.coulomb_root_windows[1, p]
            hi = fold.coulomb_root_windows[2, p]
            thr = fold.thresholds_mev[p]
            x = (2.0 * sqrt(sign_v * (energy - thr)) - (lo + hi)) / (hi - lo)
            for l in 1:n_ell
                log_p = _chebval_scalar(x, view(fold.coulomb_coefficients, :, 1, l, p))
                sh = _chebval_scalar(x, view(fold.coulomb_coefficients, :, 2, l, p))
                φ = _chebval_scalar(x, view(fold.coulomb_coefficients, :, 3, l, p))
                om = _chebval_scalar(x, view(fold.coulomb_coefficients, :, 4, l, p))
                shift[p, l] = sh
                if is_open > 0.0
                    pv = exp(log_p)
                    rp = exp(0.5 * log_p)
                    p_val[p, l] = pv
                    amp[p, l] = rp * exp(im * (om - φ))
                    pot[p, l] = exp(2.0im * om) * (1.0 - exp(-2.0im * φ))
                    amp_m[p, l] = conj(rp) * exp(im * (conj(om) - conj(φ)))
                    pot_m[p, l] = exp(2.0im * conj(om)) * (1.0 - exp(-2.0im * conj(φ)))
                else
                    p_val[p, l] = 0.0 + 0.0im
                    amp[p, l] = 0.0 + 0.0im
                    pot[p, l] = 0.0 + 0.0im
                    amp_m[p, l] = 0.0 + 0.0im
                    pot_m[p, l] = 0.0 + 0.0im
                end
            end
        end
        return _CoulombValues{ComplexF64}(shift, p_val, amp, pot, amp_m, pot_m)
    end

    pw = fold.piecewise_coulomb
    n_ell = size(pw.piece_coefficients, 3)
    shift = Matrix{ComplexF64}(undef, n_pair, n_ell)
    p_val = Matrix{ComplexF64}(undef, n_pair, n_ell)
    amp = Matrix{ComplexF64}(undef, n_pair, n_ell)
    pot = Matrix{ComplexF64}(undef, n_pair, n_ell)
    amp_m = Matrix{ComplexF64}(undef, n_pair, n_ell)
    pot_m = Matrix{ComplexF64}(undef, n_pair, n_ell)

    @inbounds for p in 1:n_pair
        thr = fold.thresholds_mev[p]
        if pw.pair_is_neutral[p]
            s_n, p_n, a_n, v_n, am_n, vm_n = neutral_pair_coulomb(
                energy,
                ref_real,
                thr,
                pw.pair_reduced_mass_mev[p],
                pw.pair_channel_radius_fm[p],
                n_ell,
            )
            shift[p, :] = s_n
            p_val[p, :] = p_n
            amp[p, :] = a_n
            pot[p, :] = v_n
            amp_m[p, :] = am_n
            pot_m[p, :] = vm_n
            continue
        end

        j = count(s -> ref_real >= s, view(pw.splits_cm, p, :)) + 1
        lo = pw.piece_windows[1, j, p]
        hi = pw.piece_windows[2, j, p]
        is_open = pw.piece_is_open[j, p]
        is_lin = pw.piece_is_linear[j, p]
        own = energy - thr
        sign_v = is_open > 0.0 ? 1.0 : -1.0
        coord = is_lin > 0.0 ? energy : sqrt(sign_v * own)
        x = (2.0 * coord - (lo + hi)) / (hi - lo)
        active = is_open > 0.0 && is_lin == 0.0
        gam_term = active ? pw.pair_gamow_scale[p] / coord : 0.0 + 0.0im

        for l in 1:n_ell
            log_p_raw = _chebval_scalar(x, view(pw.piece_coefficients, :, 1, l, j, p))
            sh = _chebval_scalar(x, view(pw.piece_coefficients, :, 2, l, j, p))
            φ = _chebval_scalar(x, view(pw.piece_coefficients, :, 3, l, j, p))
            om = _chebval_scalar(x, view(pw.piece_coefficients, :, 4, l, j, p))
            shift[p, l] = sh
            if active
                log_p = log_p_raw - gam_term
                pv = exp(log_p)
                rp = exp(0.5 * log_p)
                p_val[p, l] = pv
                amp[p, l] = rp * exp(im * (om - φ))
                pot[p, l] = exp(2.0im * om) * (1.0 - exp(-2.0im * φ))
                amp_m[p, l] = conj(rp) * exp(im * (conj(om) - conj(φ)))
                pot_m[p, l] = exp(2.0im * conj(om)) * (1.0 - exp(-2.0im * conj(φ)))
            else
                p_val[p, l] = 0.0 + 0.0im
                amp[p, l] = 0.0 + 0.0im
                pot[p, l] = 0.0 + 0.0im
                amp_m[p, l] = 0.0 + 0.0im
                pot_m[p, l] = 0.0 + 0.0im
            end
        end
    end
    return _CoulombValues{ComplexF64}(shift, p_val, amp, pot, amp_m, pot_m)
end

function _neutral_pair_shift_p_and_slope(
        energy::ComplexF64,
        ref_real::Float64,
        threshold_mev::Float64,
        reduced_mass_mev::Float64,
        radius_fm::Float64,
        n_ell::Int,
        dz::Float64,
    )
    is_open = ref_real >= threshold_mev
    own = energy - threshold_mev
    c_m = 2.0 * reduced_mass_mev * (radius_fm / HBAR_C_MEV_FM)^2
    s = Vector{ComplexF64}(undef, n_ell)
    ds = Vector{ComplexF64}(undef, n_ell)
    p = zeros(ComplexF64, n_ell)
    dp = zeros(ComplexF64, n_ell)

    if is_open
        ρ = sqrt(2.0 * reduced_mass_mev * own) * radius_fm / HBAR_C_MEV_FM
        drho = abs(ρ) > 1.0e-30 ? (0.5 * c_m / ρ) * dz : 0.0 + 0.0im
        lp = Vector{ComplexF64}(undef, n_ell)
        lm = Vector{ComplexF64}(undef, n_ell)
        dlp = Vector{ComplexF64}(undef, n_ell)
        dlm = Vector{ComplexF64}(undef, n_ell)
        lp[1] = im * ρ
        lm[1] = -im * ρ
        dlp[1] = im * drho
        dlm[1] = -im * drho
        num = ρ * ρ
        dnum = 2.0 * ρ * drho
        @inbounds for j in 1:(n_ell - 1)
            den_p = j - lp[j]
            den_m = j - lm[j]
            lp[j + 1] = num / den_p - j
            lm[j + 1] = num / den_m - j
            dlp[j + 1] = (dnum * den_p + num * dlp[j]) / (den_p * den_p)
            dlm[j + 1] = (dnum * den_m + num * dlm[j]) / (den_m * den_m)
        end
        @inbounds for k in 1:n_ell
            s[k] = 0.5 * (lp[k] + lm[k])
            ds[k] = 0.5 * (dlp[k] + dlm[k])
            p[k] = -0.5im * (lp[k] - lm[k])
            dp[k] = -0.5im * (dlp[k] - dlm[k])
        end
    else
        ρ_c = sqrt(2.0 * reduced_mass_mev * (-own)) * radius_fm / HBAR_C_MEV_FM
        drho_c = abs(ρ_c) > 1.0e-30 ? (-0.5 * c_m / ρ_c) * dz : 0.0 + 0.0im
        s[1] = -ρ_c
        ds[1] = -drho_c
        num = -(ρ_c * ρ_c)
        dnum = -2.0 * ρ_c * drho_c
        @inbounds for j in 1:(n_ell - 1)
            den = j - s[j]
            s[j + 1] = num / den - j
            ds[j + 1] = (dnum * den + num * ds[j]) / (den * den)
        end
    end
    return s, p, ds, dp
end

function _clipped_shift_p_and_slope(fold::AnalyticFold, z::ComplexF64)
    c_lo, c_hi = fold.coulomb_window_mev[1], fold.coulomb_window_mev[2]
    w_lo, w_hi = fold.window_mev[1], fold.window_mev[2]
    half = 0.5 * (w_hi - w_lo)
    ρ = fold.pole_ellipse
    ellipse_imag = 0.5 * (ρ - 1.0 / ρ) * half
    depth = min(0.5 * (c_hi - c_lo), max(1.2 * ellipse_imag, 0.1 * half))

    re_z = real(z)
    re_clip = clamp(re_z, c_lo, c_hi)
    im_clip = clamp(imag(z), -depth, depth)
    clipped = ComplexF64(re_clip, im_clip)
    dz = (c_lo < re_z < c_hi) ? 1.0 : 0.0

    n_pair = length(fold.thresholds_mev)
    if fold.piecewise_coulomb === nothing
        n_ell = size(fold.coulomb_coefficients, 3)
        sh = Matrix{ComplexF64}(undef, n_pair, n_ell)
        pv = Matrix{ComplexF64}(undef, n_pair, n_ell)
        dsh = Matrix{ComplexF64}(undef, n_pair, n_ell)
        dpv = Matrix{ComplexF64}(undef, n_pair, n_ell)
        @inbounds for p in 1:n_pair
            sign_v = fold.open_pairs[p] > 0.0 ? 1.0 : -1.0
            is_open = fold.open_pairs[p]
            lo = fold.coulomb_root_windows[1, p]
            hi = fold.coulomb_root_windows[2, p]
            thr = fold.thresholds_mev[p]
            u = sqrt(sign_v * (clipped - thr))
            du_dz = (0.5 * sign_v / u) * dz
            x = (2.0 * u - (lo + hi)) / (hi - lo)
            dx_dz = (2.0 / (hi - lo)) * du_dz
            for l in 1:n_ell
                log_p, dlogp_dx = _cheb_val_and_deriv(x, view(fold.coulomb_coefficients, :, 1, l, p))
                s_v, ds_dx = _cheb_val_and_deriv(x, view(fold.coulomb_coefficients, :, 2, l, p))
                sh[p, l] = s_v
                dsh[p, l] = ds_dx * dx_dz
                if is_open > 0.0
                    pe = exp(log_p)
                    pv[p, l] = pe
                    dpv[p, l] = pe * dlogp_dx * dx_dz
                else
                    pv[p, l] = 0.0 + 0.0im
                    dpv[p, l] = 0.0 + 0.0im
                end
            end
        end
        return sh, pv, dsh, dpv
    end

    pw = fold.piecewise_coulomb
    n_ell = size(pw.piece_coefficients, 3)
    sh = Matrix{ComplexF64}(undef, n_pair, n_ell)
    pv = Matrix{ComplexF64}(undef, n_pair, n_ell)
    dsh = Matrix{ComplexF64}(undef, n_pair, n_ell)
    dpv = Matrix{ComplexF64}(undef, n_pair, n_ell)

    @inbounds for p in 1:n_pair
        thr = fold.thresholds_mev[p]
        if pw.pair_is_neutral[p]
            sn, pn, dsn, dpn = _neutral_pair_shift_p_and_slope(
                clipped,
                re_clip,
                thr,
                pw.pair_reduced_mass_mev[p],
                pw.pair_channel_radius_fm[p],
                n_ell,
                dz,
            )
            sh[p, :] = sn
            pv[p, :] = pn
            dsh[p, :] = dsn
            dpv[p, :] = dpn
            continue
        end

        j = count(s -> re_clip >= s, view(pw.splits_cm, p, :)) + 1
        lo = pw.piece_windows[1, j, p]
        hi = pw.piece_windows[2, j, p]
        is_open = pw.piece_is_open[j, p]
        is_lin = pw.piece_is_linear[j, p]
        active = is_open > 0.0 && is_lin == 0.0

        if is_lin > 0.0
            x = (2.0 * clipped - (lo + hi)) / (hi - lo)
            dx_dz = (2.0 / (hi - lo)) * dz
            du_dz = 0.0 + 0.0im
            u = 1.0 + 0.0im
        else
            sign_v = is_open > 0.0 ? 1.0 : -1.0
            u = sqrt(sign_v * (clipped - thr))
            du_dz = (0.5 * sign_v / u) * dz
            x = (2.0 * u - (lo + hi)) / (hi - lo)
            dx_dz = (2.0 / (hi - lo)) * du_dz
        end
        gam = pw.pair_gamow_scale[p]

        for l in 1:n_ell
            log_p_raw, dlogp_dx = _cheb_val_and_deriv(x, view(pw.piece_coefficients, :, 1, l, j, p))
            s_v, ds_dx = _cheb_val_and_deriv(x, view(pw.piece_coefficients, :, 2, l, j, p))
            sh[p, l] = s_v
            dsh[p, l] = ds_dx * dx_dz
            if active
                log_p = log_p_raw - gam / u
                pe = exp(log_p)
                pv[p, l] = pe
                dlogp_dz = dlogp_dx * dx_dz + (gam / (u * u)) * du_dz
                dpv[p, l] = pe * dlogp_dz
            else
                pv[p, l] = 0.0 + 0.0im
                dpv[p, l] = 0.0 + 0.0im
            end
        end
    end
    return sh, pv, dsh, dpv
end

function _sector_l_and_p(
        sector::SectorSpec, shift::AbstractMatrix{CT}, penetrability::AbstractMatrix{CT}
    ) where {CT <: Number}
    n_ch = length(sector.ells)
    l_val = Vector{CT}(undef, n_ch)
    p_sec = Vector{CT}(undef, n_ch)
    @inbounds for c in 1:n_ch
        pi = sector.pair_indices[c]
        li = sector.ells[c] + 1
        pc = penetrability[pi, li]
        p_sec[c] = pc
        l_val[c] = shift[pi, li] - sector.boundary_conditions[c] + im * pc
    end
    return l_val, p_sec
end

function _sector_l_slope(
        sector::SectorSpec, dshift::AbstractMatrix{CT}, dp::AbstractMatrix{CT}
    ) where {CT <: Number}
    n_ch = length(sector.ells)
    dl = Vector{CT}(undef, n_ch)
    @inbounds for c in 1:n_ch
        pi = sector.pair_indices[c]
        li = sector.ells[c] + 1
        dl[c] = dshift[pi, li] + im * dp[pi, li]
    end
    return dl
end

# --- Broadening and rational Brune response ---------------------------------

function _compute_broadening_widths(
        spec::ProblemSpec, formal_primal::Params{Float64}, fold::AnalyticFold
    )
    s0 = spec.pairs[1].separation_energy_mev
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    out = Vector{Vector{Float64}}(undef, length(spec.sectors))

    for (s_idx, (sector_spec, sector, is_searched)) in enumerate(
            zip(spec.sectors, formal_primal.sectors, fold.searched)
        )
        n_lvl = length(sector.energies_mev)
        h = zeros(Float64, n_lvl)
        if !is_searched || n_lvl == 0
            out[s_idx] = h
            continue
        end
        n_ch = length(sector_spec.ells)
        eye_c = Matrix{ComplexF64}(I, n_ch, n_ch)
        for j in 1:n_lvl
            e_cm = sector.energies_mev[j] - s0
            (lo <= e_cm <= hi) || continue
            coul = _eval_coulomb_single(fold, ComplexF64(e_cm, 0.0), e_cm)
            l_val, p_val = _sector_l_and_p(sector_spec, coul.shift, coul.penetrability)
            r_bg, _ = sector_background(sector_spec, sector, e_cm + s0)
            g_col = ComplexF64.(view(sector.gammas, :, j))
            eff_g = if r_bg === nothing
                g_col
            else
                m = eye_c .- ComplexF64.(r_bg) .* transpose(l_val)
                _small_solve_vec(m, g_col)
            end
            width = 2.0 * sum(real(p_val[c]) * abs2(eff_g[c]) for c in 1:n_ch)
            missing = _WIDTH_FLOOR_MEV - width
            if missing > 0.0
                h[j] = 0.5 * missing
            end
        end
        out[s_idx] = h
    end
    return out
end

function _build_broadened_state(
        spec::ProblemSpec, params::Params{T}, fold::AnalyticFold
    ) where {T <: Number}
    params_primal = _primal_params(params)
    s0 = spec.pairs[1].separation_energy_mev
    n_sec = length(spec.sectors)

    formal_secs = Vector{SectorParams{Float64}}(undef, n_sec)
    eigvecs_by_sec = Vector{Union{Nothing, Matrix{Float64}}}(undef, n_sec)
    n_mats_by_sec = Vector{Union{Nothing, Matrix{Float64}}}(undef, n_sec)

    for s_idx in 1:n_sec
        sector_spec = spec.sectors[s_idx]
        sector_p = params_primal.sectors[s_idx]
        if !sector_p.observed
            formal_secs[s_idx] = sector_p
            eigvecs_by_sec[s_idx] = nothing
            n_mats_by_sec[s_idx] = nothing
        elseif isempty(sector_p.energies_mev)
            formal_secs[s_idx] = SectorParams{Float64}(
                sector_p.energies_mev, sector_p.gammas, sector_p.r0_triu, sector_p.r1_diag, false
            )
            eigvecs_by_sec[s_idx] = zeros(Float64, 0, 0)
            n_mats_by_sec[s_idx] = zeros(Float64, 0, 0)
        else
            shifts_p, slopes_p = level_shifts_and_slopes(spec, sector_spec, sector_p.energies_mev)
            r0_p = sector_spec.has_background ? _unpack_r0_generic(sector_p.r0_triu, length(sector_spec.ells)) : nothing
            r1_p = sector_spec.has_background_slope ? sector_p.r1_diag : nothing
            _, n_p = brune_matrices(
                sector_p.energies_mev,
                sector_p.gammas,
                shifts_p,
                slopes_p,
                sector_spec.boundary_conditions;
                r0 = r0_p,
                r1_diag = r1_p,
                reference_energy_mev = sector_spec.background_reference_mev,
            )
            formal_e, formal_g, a_p = brune_to_formal(
                sector_p.energies_mev,
                sector_p.gammas,
                shifts_p,
                slopes_p,
                sector_spec.boundary_conditions;
                r0 = r0_p,
                r1_diag = r1_p,
                reference_energy_mev = sector_spec.background_reference_mev,
            )
            formal_secs[s_idx] = SectorParams{Float64}(
                formal_e, formal_g, sector_p.r0_triu, sector_p.r1_diag, false
            )
            eigvecs_by_sec[s_idx] = a_p
            n_mats_by_sec[s_idx] = n_p
        end
    end

    formal_primal = Params{Float64}(formal_secs)
    half_widths = _compute_broadening_widths(spec, formal_primal, fold)

    RT = float(T)
    shifted_energies = Vector{Vector{Complex{RT}}}(undef, n_sec)
    brune_states = Vector{Union{Nothing, BruneSectorState}}(undef, n_sec)
    δ_m = Vector{Union{Nothing, Matrix{Float64}}}(undef, n_sec)

    for s_idx in 1:n_sec
        sector = params.sectors[s_idx]
        h = half_widths[s_idx]
        if sector.observed && any(>(0.0), h) && !isempty(h)
            na = n_mats_by_sec[s_idx]::Matrix{Float64} * eigvecs_by_sec[s_idx]::Matrix{Float64}
            dm = na * (h .* transpose(na))
            δ_m[s_idx] = 0.5 .* (dm .+ transpose(dm))
        else
            δ_m[s_idx] = nothing
        end
        brune_states[s_idx], shifted_energies[s_idx] = _sector_broadened(spec, spec.sectors[s_idx], sector, h)
    end

    return _BroadenedState{RT}(formal_primal, half_widths, shifted_energies, brune_states, δ_m)
end

# The parameter-dependent part of the broadened state of one sector: the Brune state
# of an observed sector, or the formal energies shifted by `-i h` (`h` is primal).
function _sector_broadened(
        spec::ProblemSpec, sector_spec::SectorSpec, sector::SectorParams{T}, h::AbstractVector{Float64}
    ) where {T <: Number}
    RT = float(T)
    sector.observed && return brune_sector_state(spec, sector_spec, sector), Complex{RT}[]
    s0 = spec.pairs[1].separation_energy_mev
    n_lvl = length(sector.energies_mev)
    ev = Vector{Complex{RT}}(undef, n_lvl)
    @inbounds for j in 1:n_lvl
        ev[j] = Complex{RT}(RT(sector.energies_mev[j]) - RT(s0), -RT(h[j]))
    end
    return nothing, ev
end

# The transition block `T_ij` (n_ch x n_ch) of one sector at the complex entrance
# energy `energy`, from the Coulomb values of the fold.
function _sector_fold_t(
        spec::ProblemSpec,
        sector_spec::SectorSpec,
        sector::SectorParams{T},
        brune_state::Union{Nothing, BruneSectorState},
        delta_m::Union{Nothing, Matrix{Float64}},
        shifted_energies::AbstractVector,
        shift::AbstractMatrix{CT},
        penetrability::AbstractMatrix{CT},
        amplitude::AbstractMatrix{CT},
        potential::AbstractMatrix{CT},
        energy::ComplexF64,
    ) where {T <: Number, CT <: Number}
    s0 = spec.pairs[1].separation_energy_mev
    energy_ex = energy + s0
    OUT = complex(float(promote_type(T, real(CT))))
    n_ch = length(sector_spec.ells)
    l_minus_b, _ = _sector_l_and_p(sector_spec, shift, penetrability)
    r_bg, _ = sector_background(sector_spec, sector, energy_ex)

    response = if sector.observed
        st = brune_state::BruneSectorState
        brune_rmatrix_response(
            st.m_mat,
            st.n_mat,
            st.g_eff,
            l_minus_b,
            energy_ex;
            r_bg = r_bg,
            delta_m = delta_m,
            decoupled = st.decoupled,
        )
    else
        reduced_rmatrix_response(shifted_energies, sector.gammas, l_minus_b, energy; r_bg = r_bg)
    end

    t = Matrix{OUT}(undef, n_ch, n_ch)
    @inbounds for j in 1:n_ch, i in 1:n_ch
        pi_i, li_i = sector_spec.pair_indices[i], sector_spec.ells[i] + 1
        pi_j, li_j = sector_spec.pair_indices[j], sector_spec.ells[j] + 1
        amp_i, amp_j = amplitude[pi_i, li_i], amplitude[pi_j, li_j]
        t[i, j] = (i == j ? OUT(potential[pi_i, li_i]) : zero(OUT)) - 2.0im * OUT(amp_i) * response[i, j] * OUT(amp_j)
    end
    return t
end

function _t_matrix_from_coulomb(
        spec::ProblemSpec,
        params::Params{T},
        bstate::_BroadenedState,
        shift::AbstractMatrix{CT},
        penetrability::AbstractMatrix{CT},
        amplitude::AbstractMatrix{CT},
        potential::AbstractMatrix{CT},
        energy::ComplexF64,
    ) where {T <: Number, CT <: Number}
    OUT = complex(float(promote_type(T, real(CT))))
    t_vals = Vector{OUT}(undef, length(spec.transitions))
    k = 0
    for (s_idx, (sector_spec, sector)) in enumerate(zip(spec.sectors, params.sectors))
        t = _sector_fold_t(
            spec,
            sector_spec,
            sector,
            bstate.brune_states[s_idx],
            bstate.delta_m[s_idx],
            bstate.shifted_energies[s_idx],
            shift,
            penetrability,
            amplitude,
            potential,
            energy,
        )
        # Row-major flatten matching Transition ordering (ch_in outer, ch_out inner).
        n_ch = size(t, 1)
        @inbounds for i in 1:n_ch, j in 1:n_ch
            t_vals[k += 1] = t[i, j]
        end
    end
    return t_vals
end

function _t_matrix_and_conjugate(
        spec::ProblemSpec,
        params::Params{T},
        bstate::_BroadenedState{T},
        fold::AnalyticFold,
        energy::ComplexF64,
        ref_real::Float64,
    ) where {T <: Number}
    coul = _eval_coulomb_single(fold, energy, ref_real)
    t_vals = _t_matrix_from_coulomb(
        spec, params, bstate, coul.shift, coul.penetrability, coul.amplitude, coul.potential, energy
    )
    mirrored = _t_matrix_from_coulomb(
        spec,
        params,
        bstate,
        conj.(coul.shift),
        conj.(coul.penetrability),
        coul.amplitude_mirror,
        coul.potential_mirror,
        conj(energy),
    )
    return t_vals, conj.(mirrored)
end

function _cross_section_complex(
        spec::ProblemSpec,
        params::Params{T},
        bstate::_BroadenedState{T},
        fold::AnalyticFold,
        energies::AbstractVector{ComplexF64},
        ref_reals::AbstractVector{Float64},
        exit_pair_index::Int,
    ) where {T <: Number}
    entrance = spec.pairs[1]
    θ = fold.theta_deg
    half_width = fold.half_width_deg
    n_theta = length(θ)
    inter_coeffs = _interference_power_coefficients(spec)

    ep_slices = isempty(fold.exit_pairs) ?
        [(exit_pair_index, 1:n_theta)] :
        collect(zip(fold.exit_pairs, fold.exit_angle_slices))

    table_groups = Tuple{Int, Vector{Any}, Vector{Int}}[]
    for (ep, sl) in ep_slices
        nuc_idx = _nuclear_transitions(spec, ep)
        tbls = Any[]
        for k in sl
            if fold.windowed
                push!(tbls, _window_tables(spec, θ[k], half_width[k], ep))
            else
                push!(tbls, _angular_tables(spec, θ[k], ep))
            end
        end
        push!(table_groups, (ep, tbls, nuc_idx))
    end

    CT = Complex{float(T)}
    n_e = length(energies)
    out = Matrix{CT}(undef, n_e, n_theta)

    for (ei, (ez, ref_r)) in enumerate(zip(energies, ref_reals))
        t_vals, t_tilde = _t_matrix_and_conjugate(spec, params, bstate, fold, ez, ref_r)
        k_in = sqrt(2.0 * entrance.reduced_mass_mev * ez) / HBAR_C_MEV_FM
        η_in = entrance.charge_product == 0 ? 0.0 + 0.0im :
            (FINE_STRUCTURE_CONSTANT * entrance.charge_product * entrance.reduced_mass_mev / (HBAR_C_MEV_FM * k_in))

        col = 0
        for (ep, tbls, nuc_idx) in table_groups
            for tbl in tbls
                col += 1
                out[ei, col] = _cross_section_form(
                    spec, tbl, t_vals, t_tilde, k_in, η_in, ep;
                    nuc_idx = nuc_idx, inter_coeffs = inter_coeffs,
                )
            end
        end
    end
    return out
end

# --- Ehrlich-Aberth pole search and contour placement (primal only) ---------

function _brune_pole_seeds(
        spec::ProblemSpec,
        sector_spec::SectorSpec,
        sector::SectorParams{Float64},
        fold::AnalyticFold,
        energies::Vector{Float64},
        gammas::Matrix{Float64},
    )
    n_lvl = length(energies)
    n_ch = length(sector_spec.ells)
    s0 = spec.pairs[1].separation_energy_mev
    w_lo, w_hi = fold.window_mev[1], fold.window_mev[2]
    half = 0.5 * (w_hi - w_lo)
    eye_c = Matrix{Float64}(I, n_ch, n_ch)
    diag_e = Matrix{Float64}(Diagonal(energies))
    sort_perm = sortperm(energies)
    inv_perm = invperm(sort_perm)

    function brune_matrix(x::Float64)
        sh, pv, _, _ = _clipped_shift_p_and_slope(fold, ComplexF64(x, 0.0))
        l_val, p_ch = _sector_l_and_p(sector_spec, sh, pv)
        s_minus_b = real.(l_val)
        p_real = max.(real.(p_ch), 0.0)
        r_bg, _ = sector_background(sector_spec, sector, x + s0)
        if r_bg === nothing
            cal = diag_e .- transpose(gammas) * (s_minus_b .* gammas)
            m_bg = eye_c
            finite = all(isfinite, cal)
        else
            r_real = Float64.(real.(r_bg))
            m_bg = eye_c .- r_real .* transpose(s_minus_b)
            fac = lu(m_bg; check = false)
            if issuccess(fac)
                dressed = fac \ gammas
                cal = diag_e .- transpose(gammas) * (s_minus_b .* dressed)
                finite = all(isfinite, cal) && all(isfinite, m_bg)
            else
                cal = diag_e
                finite = false
            end
        end
        cal = 0.5 .* (cal .+ transpose(cal))
        safe_cal = finite ? cal : diag_e
        return safe_cal, p_real, m_bg, finite
    end

    function brune_eigs_and_det(x::Float64)
        cal, _, m_bg, finite = brune_matrix(x)
        det_m = finite ? det(m_bg) : 1.0
        return eigvals(Symmetric(cal)), det_m, finite
    end

    eigs_lo, det_lo0, fin_lo = brune_eigs_and_det(w_lo)
    eigs_hi, det_hi0, fin_hi = brune_eigs_and_det(w_hi)

    lo_k = fill(w_lo, n_lvl)
    hi_k = fill(w_hi, n_lvl)
    g_lo_k = eigs_lo .- w_lo
    g_hi_k = eigs_hi .- w_hi
    det_lo_k = fill(det_lo0, n_lvl)
    det_hi_k = fill(det_hi0, n_lvl)
    fin_k = fill(fin_lo && fin_hi, n_lvl)

    for _ in 1:_N_BRUNE_BISECT
        for r in 1:n_lvl
            mid_r = 0.5 * (lo_k[r] + hi_k[r])
            eigs_m, det_m, fin_m = brune_eigs_and_det(mid_r)
            g_mid = eigs_m[r] - mid_r
            if g_mid > 0.0
                lo_k[r] = mid_r
                g_lo_k[r] = g_mid
                det_lo_k[r] = det_m
            else
                hi_k[r] = mid_r
                g_hi_k[r] = g_mid
                det_hi_k[r] = det_m
            end
            fin_k[r] = fin_k[r] && fin_m
        end
    end

    e_brune = 0.5 .* (lo_k .+ hi_k)
    half_w = Vector{Float64}(undef, n_lvl)
    fin_end = Vector{Bool}(undef, n_lvl)
    for r in 1:n_lvl
        cal, p_real, m_bg, finite = brune_matrix(e_brune[r])
        eig = eigen(Symmetric(cal))
        vec_r = view(eig.vectors, :, r)
        raw_amp = gammas * vec_r
        amp = if finite
            fac = lu(m_bg; check = false)
            issuccess(fac) ? (fac \ raw_amp) : fill(NaN, n_ch)
        else
            copy(raw_amp)
        end
        hw = sum(p_real[c] * amp[c]^2 for c in 1:n_ch)
        half_w[r] = hw
        fin_end[r] = finite && isfinite(hw)
    end

    ρ = fold.pole_ellipse
    valid_rank = Vector{Bool}(undef, n_lvl)
    seeds_rank = Vector{ComplexF64}(undef, n_lvl)
    for r in 1:n_lvl
        bracketed = (g_lo_k[r] >= 0.0) && (g_hi_k[r] <= 0.0)
        no_asymptote = (det_lo_k[r] * det_hi_k[r]) > 0.0
        valid_rank[r] = bracketed && fin_k[r] && fin_end[r] && no_asymptote

        denom = max((g_lo_k[r] - g_hi_k[r]) / max(hi_k[r] - lo_k[r], 1.0e-12), 1.0)
        obs_hw = half_w[r] / denom
        x_scaled = clamp((2.0 * e_brune[r] - w_lo - w_hi) / (w_hi - w_lo), -0.99, 0.99)
        ellipse_y = 0.5 * (ρ - 1.0 / ρ) * half * sqrt(1.0 - x_scaled^2)
        max_im = max(0.4 * ellipse_y, 1.0e-4)
        im_r = clamp(obs_hw, 1.0e-6, max_im) + 1.0e-9 * r
        seeds_rank[r] = ComplexF64(e_brune[r], -im_r)
    end

    return valid_rank[inv_perm], seeds_rank[inv_perm]
end

function _sector_initial_poles(
        spec::ProblemSpec,
        sector_spec::SectorSpec,
        sector::SectorParams{Float64},
        fold::AnalyticFold,
        energies_broad::Vector{ComplexF64},
    )
    s0 = spec.pairs[1].separation_energy_mev
    energies_re = real.(energies_broad)
    gammas = sector.gammas
    n_lvl = length(energies_broad)
    n_ch = length(sector_spec.ells)
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    ρ = fold.pole_ellipse

    function eff_l_at(z::ComplexF64)
        sh, pv, _, _ = _clipped_shift_p_and_slope(fold, z)
        l_val, _ = _sector_l_and_p(sector_spec, sh, pv)
        r_bg, _ = sector_background(sector_spec, sector, z + s0)
        if r_bg === nothing
            return Matrix{ComplexF64}(Diagonal(l_val))
        end
        m = Matrix{ComplexF64}(I, n_ch, n_ch) .- ComplexF64.(r_bg) .* transpose(l_val)
        return l_val .* _small_solve(m, Matrix{ComplexF64}(I, n_ch, n_ch))
    end

    diag_start = Vector{ComplexF64}(undef, n_lvl)
    in_ellipse = Vector{Bool}(undef, n_lvl)
    @inbounds for j in 1:n_lvl
        ej = energies_broad[j]
        leff = eff_l_at(ej)
        g_j = view(gammas, :, j)
        ds = transpose(g_j) * (leff * g_j)
        z0 = ej - ds - im * (1.0e-9 * j)
        diag_start[j] = z0
        in_ellipse[j] = (_bernstein_complex(ComplexF64(_fold_scaled(lo, hi, ej))) < ρ) &&
            (_bernstein_complex(ComplexF64(_fold_scaled(lo, hi, z0))) < ρ)
    end

    c_lo, c_hi = fold.coulomb_window_mev[1], fold.coulomb_window_mev[2]
    samples = (ComplexF64(c_lo, 0.0), ComplexF64(mid, 0.0), ComplexF64(c_hi, 0.0))
    row_bound = zeros(Float64, n_lvl)
    for zs in samples
        cs = abs.(transpose(gammas) * (eff_l_at(zs) * gammas))
        @inbounds for i in 1:n_lvl
            rs = sum(view(cs, i, :))
            if rs > row_bound[i]
                row_bound[i] = rs
            end
        end
    end

    reach = 0.5 * (ρ + 1.0 / ρ) * half
    keep_diag = Vector{Bool}(undef, n_lvl)
    @inbounds for j in 1:n_lvl
        outside_gap = max(abs(energies_broad[j] - mid) - reach, 0.0)
        safely_outside = (outside_gap > 0.0) &&
            (outside_gap > 2.0 * row_bound[j]) &&
            (abs(diag_start[j] - energies_broad[j]) < 0.5 * outside_gap)
        keep_diag[j] = in_ellipse[j] || safely_outside
    end

    n_fb = max(count(!, keep_diag), 1)
    span = hi - lo
    fallback = Vector{ComplexF64}(undef, n_lvl)
    rank = 0
    @inbounds for j in 1:n_lvl
        if !keep_diag[j]
            rank += 1
        end
        grid = (rank - 0.5) / n_fb
        near_win = (c_lo <= energies_re[j] <= c_hi)
        fb_re = if near_win
            clamp(energies_re[j], lo + 0.05 * span, hi - 0.05 * span) + (grid - 0.5) * 0.02 * span
        else
            lo + grid * span
        end
        fb_im = min(0.25 * half, 0.25) * (1.0 + 0.1 * sin(Float64(j)))
        fallback[j] = ComplexF64(fb_re, -fb_im)
    end

    brune_valid, brune_start = _brune_pole_seeds(spec, sector_spec, sector, fold, energies_re, gammas)
    return ComplexF64[
        brune_valid[j] ? brune_start[j] : (keep_diag[j] ? diag_start[j] : fallback[j])
            for j in 1:n_lvl
    ]
end

function _sector_moving(z::Vector{ComplexF64}, last_step::Vector{Float64})
    eps_f = eps(Float64)
    @inbounds for j in eachindex(z)
        to_axis = max(abs(imag(z[j])), _WIDTH_FLOOR_MEV)
        noise = _POLE_ROUNDINGS * eps_f * abs(z[j])
        last_step[j] > max(_POLE_TOLERANCE * to_axis, noise) && return true
    end
    return false
end

function _find_poles(
        spec::ProblemSpec,
        formal_primal::Params{Float64},
        half_widths::Vector{Vector{Float64}},
        fold::AnalyticFold,
    )
    s0 = spec.pairs[1].separation_energy_mev
    w_lo, w_hi = fold.window_mev[1], fold.window_mev[2]
    half = 0.5 * (w_hi - w_lo)
    step_limit = min(max(0.2, 0.5 * half), 0.35)

    # The sectors are independent: search them on all threads and join the results in
    # the order of the sectors.
    n_sec = length(spec.sectors)
    found = Vector{Tuple{Vector{ComplexF64}, Vector{Float64}}}(undef, n_sec)
    n_levels = [length(sector.energies_mev) for sector in formal_primal.sectors]
    _foreach_task(sortperm(n_levels; rev = true)) do s_idx
        sector_spec, sector, is_searched = spec.sectors[s_idx], formal_primal.sectors[s_idx], fold.searched[s_idx]
        n_lvl = n_levels[s_idx]
        if !is_searched || n_lvl == 0
            found[s_idx] = (ComplexF64[], Float64[])
            return
        end

        hw = half_widths[s_idx]
        energies_broad = ComplexF64[ComplexF64(sector.energies_mev[j] - s0, -hw[j]) for j in 1:n_lvl]
        start = _sector_initial_poles(spec, sector_spec, sector, fold, energies_broad)
        gammas = sector.gammas

        z = copy(start)
        last_step = fill(Inf, n_lvl)

        for _ in 1:_N_POLE_ITERATIONS
            _sector_moving(z, last_step) || break
            z_next = Vector{ComplexF64}(undef, n_lvl)
            @inbounds for j in 1:n_lvl
                zj = z[j]
                sh, pv, dsh, dpv = _clipped_shift_p_and_slope(fold, zj)
                l_val, _ = _sector_l_and_p(sector_spec, sh, pv)
                l_slope = _sector_l_slope(sector_spec, dsh, dpv)
                r_bg, r_bg_slope = sector_background(sector_spec, sector, zj + s0)
                slope = log_determinant_slope(
                    energies_broad, gammas, l_val, l_slope, zj; r_bg = r_bg, r_bg_slope = r_bg_slope
                )
                repulsion = 0.0 + 0.0im
                for k in 1:n_lvl
                    k == j && continue
                    gap = zj - z[k]
                    if gap != 0.0
                        repulsion += inv(gap)
                    end
                end
                denom = slope - repulsion
                change = denom == 0.0 ? (0.0 + 0.0im) : inv(denom)
                isfinite(change) || (change = 0.0 + 0.0im)
                mag = abs(change)
                if mag > step_limit
                    change *= step_limit / mag
                end
                zn = zj - change
                if imag(zn) > 0.0
                    zn = ComplexF64(real(zn), -min(imag(zn), 0.1 * half))
                end
                z_next[j] = zn
                last_step[j] = abs(zj - zn)
            end
            z = z_next
        end
        found[s_idx] = (z, last_step)
    end
    poles_all = reduce(vcat, (f[1] for f in found); init = ComplexF64[])
    steps_all = reduce(vcat, (f[2] for f in found); init = Float64[])
    return poles_all, steps_all
end

function _subtracted_poles(fold::AnalyticFold, poles::AbstractVector{ComplexF64})
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    ρ = fold.pole_ellipse
    return Bool[
        (_bernstein_complex(ComplexF64(_fold_scaled(lo, hi, p))) < ρ) &&
            (imag(p) < -0.25 * _WIDTH_FLOOR_MEV)
            for p in poles
    ]
end

function _place_circles(fold::AnalyticFold, poles::Vector{ComplexF64})
    n = length(poles)
    n == 0 && return _Circles(ComplexF64[], Float64[], Float64[])

    use = _subtracted_poles(fold, poles)
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    half = 0.5 * (hi - lo)
    parked = ComplexF64(0.5 * (lo + hi), -0.5 * half)
    z = ComplexF64[use[i] ? poles[i] : parked for i in 1:n]
    depth = Float64[abs(imag(zi)) for zi in z]

    linked = Matrix{Bool}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        if i == j
            linked[i, j] = true
        else
            both = use[i] && use[j]
            linked[i, j] = both && (abs(z[i] - z[j]) < _CLUSTER_FRACTION * min(depth[i], depth[j]))
        end
    end

    # Transitive closure over active close pole pairs.
    n_pow = ceil(Int, log2(max(n, 2)))
    lmat = Float64[linked[i, j] ? 1.0 : 0.0 for i in 1:n, j in 1:n]
    for _ in 1:n_pow
        lmat = Float64.(lmat * lmat .> 0.0)
    end

    members = vec(sum(lmat; dims = 2))
    centre = Vector{ComplexF64}(undef, n)
    radius = Vector{Float64}(undef, n)
    weight = Vector{Float64}(undef, n)
    thresholds = fold.thresholds_mev
    radius_cap = fold.piecewise_coulomb !== nothing ? 0.25 * half : half

    @inbounds for i in 1:n
        acc = 0.0 + 0.0im
        for j in 1:n
            lmat[i, j] > 0.0 && (acc += z[j])
        end
        ci = acc / members[i]
        centre[i] = ci
        to_axis = abs(imag(ci))
        to_others = Inf
        for j in 1:n
            if use[i] && use[j] && lmat[i, j] == 0.0
                d = abs(ci - z[j])
                d < to_others && (to_others = d)
            end
        end
        to_thr = minimum(abs(ci - thr) for thr in thresholds)
        radius[i] = _RADIUS_FRACTION * min(min(to_axis, to_thr), min(to_others, radius_cap))
        weight[i] = use[i] ? inv(members[i]) : 0.0
    end
    return _Circles(centre, radius, weight)
end

function _kept_circles(fold::AnalyticFold, circles::_Circles)
    n = length(circles.weight)
    if fold.n_circles === nothing || fold.n_circles >= n
        return circles
    end
    # Active (weight > 0) circles first, preserving relative order.
    order = sortperm([w == 0.0 for w in circles.weight]; alg = MergeSort)[1:fold.n_circles]
    return _Circles(circles.centre[order], circles.radius[order], circles.weight[order])
end

function _fold_kernel(z::ComplexF64, energy::Float64, σ::Float64)
    if σ > 0.0
        arg = (energy - z) / (sqrt(2.0) * σ)
        return im * sqrt(0.5 * pi) / σ * SpecialFunctions.erfcx(-im * arg)
    end
    return inv(z - energy)
end

# --- Main analytic fold evaluation and self-diagnostics ---------------------

struct _Parts{RT <: Real, CT <: Number}
    poles::Vector{ComplexF64}
    last_step::Vector{Float64}
    circles::_Circles
    remainder::Matrix{RT}
    folded::Vector{RT}
    _phantom::Type{CT}
end

# The parameter-free geometry of one fold evaluation at the primal point: poles,
# circles, contour nodes and the Cauchy and Gaussian kernel matrices. Small shifts of
# the contours do not change the Cauchy integrals, so the derivatives keep it fixed.
function _fold_geometry(spec::ProblemSpec, bstate::_BroadenedState, fold::AnalyticFold)
    poles, last_step = _find_poles(spec, bstate.formal_primal, bstate.half_widths, fold)
    placed = _place_circles(fold, poles)
    circles = _kept_circles(fold, placed)

    u = fold.circle_nodes
    n_u = length(u)
    n_circ = length(circles.centre)
    n_cpts = n_circ * n_u

    z_circ = Vector{ComplexF64}(undef, n_cpts)
    ref_circ = Vector{Float64}(undef, n_cpts)
    dz = Vector{ComplexF64}(undef, n_cpts)
    @inbounds for m in 1:n_u, c in 1:n_circ
        idx = (c - 1) * n_u + m
        z_circ[idx] = circles.centre[c] + circles.radius[c] * u[m]
        ref_circ[idx] = real(circles.centre[c])
        dz[idx] = -(circles.weight[c] * circles.radius[c]) * u[m] / n_u
    end

    nodes = fold.node_energies_mev
    n_node = length(nodes)
    cauchy = Matrix{ComplexF64}(undef, n_node, n_cpts)
    @inbounds for idx in 1:n_cpts, k in 1:n_node
        cauchy[k, idx] = inv(z_circ[idx] - nodes[k])
    end
    n_q = length(fold.energies_mev)
    kernel = Matrix{ComplexF64}(undef, n_q, n_cpts)
    # Angular distributions repeat each (energy, sigma) at several angles. Evaluate
    # the kernel once for each pair and copy it to the other rows.
    first_row = Dict{Tuple{Float64, Float64}, Int}()
    source = Int[get!(first_row, (fold.energies_mev[q], fold.sigma_mev[q]), q) for q in 1:n_q]
    unique_rows = Int[q for q in 1:n_q if source[q] == q]
    copied_rows = Int[q for q in 1:n_q if source[q] != q]
    _foreach_chunk(n_cpts; min_chunk = 4) do range
        @inbounds for idx in range
            for q in unique_rows
                kernel[q, idx] = _fold_kernel(z_circ[idx], fold.energies_mev[q], fold.sigma_mev[q])
            end
            for q in copied_rows
                kernel[q, idx] = kernel[source[q], idx]
            end
        end
    end
    return (
        poles = poles,
        last_step = last_step,
        placed = placed,
        z_circ = z_circ,
        ref_circ = ref_circ,
        dz = dz,
        cauchy = cauchy,
        kernel = kernel,
        energies = vcat(z_circ, ComplexF64.(nodes)),
        ref_reals = vcat(ref_circ, nodes),
    )
end

function _analytic_fold_parts(
        spec::ProblemSpec, params::Params{T}, fold::AnalyticFold, exit_pair_index::Int
    ) where {T <: Number}
    RT = float(T)
    bstate = _build_broadened_state(spec, params, fold)
    geo = _fold_geometry(spec, bstate, fold)
    poles, last_step, placed = geo.poles, geo.last_step, geo.placed
    dz, cauchy, kernel = geo.dz, geo.cauchy, geo.kernel
    n_cpts = length(dz)
    n_node = length(fold.node_energies_mev)
    everywhere = _cross_section_complex(spec, params, bstate, fold, geo.energies, geo.ref_reals, exit_pair_index)

    n_theta = size(everywhere, 2)
    CT = eltype(everywhere)
    contour = Matrix{CT}(undef, n_cpts, n_theta)
    @inbounds for j in 1:n_theta, i in 1:n_cpts
        contour[i, j] = dz[i] * everywhere[i, j]
    end

    pole_term = n_cpts == 0 ? zeros(CT, n_node, n_theta) : cauchy * contour
    remainder = Matrix{RT}(undef, n_node, n_theta)
    @inbounds for j in 1:n_theta, k in 1:n_node
        remainder[k, j] = real(everywhere[n_cpts + k, j]) - 2.0 * real(pole_term[k, j])
    end

    smooth = fold.fold_weights * remainder
    n_q = length(fold.energies_mev)

    kern_term = n_cpts == 0 ? zeros(CT, n_q, n_theta) : kernel * contour
    at_rows = Vector{RT}(undef, n_q)
    @inbounds for q in 1:n_q
        th_idx = fold.angle_index[q]
        at_rows[q] = smooth[q, th_idx] + 2.0 * real(kern_term[q, th_idx])
    end

    # Reduce over Gauss-Hermite nodes using the row-major row layout from _kernel_rows.
    n_pt, n_herm = size(fold.node_weight)
    folded = Vector{RT}(undef, n_pt)
    @inbounds for i in 1:n_pt
        acc = zero(RT)
        base = (i - 1) * n_herm
        for j in 1:n_herm
            acc += at_rows[base + j] * fold.node_weight[i, j]
        end
        folded[i] = acc
    end

    return _Parts{RT, CT}(poles, last_step, placed, remainder, folded, CT)
end

"""
    FoldDiagnostics

Self-check metrics of one analytic fold at one parameter point. Access `.ok` for the combined check.
"""
struct FoldDiagnostics
    remainder_tail::Float64
    poles_found::Int
    poles_expected::Int
    poles_above_axis::Int
    search_residual::Float64
    poles_dropped::Int
end

FoldDiagnostics(
    remainder_tail::Float64,
    poles_found::Int,
    poles_expected::Int,
    poles_above_axis::Int,
    search_residual::Float64,
) = FoldDiagnostics(remainder_tail, poles_found, poles_expected, poles_above_axis, search_residual, 0)

function Base.getproperty(d::FoldDiagnostics, s::Symbol)
    if s === :ok
        return (
            getfield(d, :remainder_tail) < 1.0e-6 &&
                getfield(d, :poles_found) == getfield(d, :poles_expected) &&
                getfield(d, :poles_above_axis) == 0 &&
                getfield(d, :search_residual) < 0.05 &&
                getfield(d, :poles_dropped) == 0
        )
    end
    return getfield(d, s)
end

function Base.propertynames(d::FoldDiagnostics, private::Bool = false)
    return (:remainder_tail, :poles_found, :poles_expected, :poles_above_axis, :search_residual, :poles_dropped, :ok)
end

function Base.show(io::IO, d::FoldDiagnostics)
    return print(
        io,
        "analytic fold: remainder tail ",
        round(d.remainder_tail; sigdigits = 2),
        ", ",
        d.poles_found,
        " poles found of ",
        d.poles_expected,
        " expected, ",
        d.poles_above_axis,
        " above the axis, search residual ",
        round(d.search_residual; sigdigits = 2),
        ", ",
        d.poles_dropped,
        " without a circle",
    )
end

function _determinant_phases(
        spec::ProblemSpec,
        formal_primal::Params{Float64},
        half_widths::Vector{Vector{Float64}},
        fold::AnalyticFold,
        z_pts::Vector{ComplexF64},
        ref_reals::Vector{Float64},
    )
    s0 = spec.pairs[1].separation_energy_mev
    n_sec = length(spec.sectors)
    n_z = length(z_pts)
    phases = Matrix{ComplexF64}(undef, n_sec, n_z)

    c_sh = Vector{Matrix{ComplexF64}}(undef, n_z)
    c_pv = Vector{Matrix{ComplexF64}}(undef, n_z)
    for zi in 1:n_z
        coul = _eval_coulomb_single(fold, z_pts[zi], ref_reals[zi])
        c_sh[zi] = coul.shift
        c_pv[zi] = coul.penetrability
    end

    for (s_idx, (sector_spec, sector)) in enumerate(zip(spec.sectors, formal_primal.sectors))
        hw = half_widths[s_idx]
        n_lvl = length(sector.energies_mev)
        n_ch = length(sector_spec.ells)
        energies = ComplexF64[ComplexF64(sector.energies_mev[j] - s0, -hw[j]) for j in 1:n_lvl]
        gammas = sector.gammas

        for zi in 1:n_z
            pt = z_pts[zi]
            l_val, _ = _sector_l_and_p(sector_spec, c_sh[zi], c_pv[zi])
            r_bg, _ = sector_background(sector_spec, sector, pt + s0)
            if r_bg === nothing
                if n_lvl == 0
                    phases[s_idx, zi] = 1.0 + 0.0im
                else
                    f_mat = -(transpose(gammas) * (l_val .* gammas))
                    @inbounds for j in 1:n_lvl
                        f_mat[j, j] += energies[j] - pt
                    end
                    _, sgn = logabsdet(f_mat)
                    phases[s_idx, zi] = sgn
                end
            else
                m_mat = Matrix{ComplexF64}(I, n_ch, n_ch) .- ComplexF64.(r_bg) .* transpose(l_val)
                _, sgn_bg = logabsdet(m_mat)
                if n_lvl == 0
                    phases[s_idx, zi] = sgn_bg
                else
                    dressed = _small_solve(m_mat, ComplexF64.(gammas))
                    f_mat = -(transpose(gammas) * (l_val .* dressed))
                    @inbounds for j in 1:n_lvl
                        f_mat[j, j] += energies[j] - pt
                    end
                    _, sgn_f = logabsdet(f_mat)
                    phases[s_idx, zi] = sgn_bg * sgn_f
                end
            end
        end
    end
    return phases
end

function _winding_turns(phases::Matrix{ComplexF64})
    n_sec, n_z = size(phases)
    total = 0
    @inbounds for s in 1:n_sec
        turn_sum = 0.0
        for zi in 1:n_z
            z_next = zi == n_z ? 1 : zi + 1
            turn_sum += angle(phases[s, z_next] / phases[s, zi])
        end
        total += round(Int, turn_sum / (2.0 * pi))
    end
    return total
end

function _winding_number(
        spec::ProblemSpec,
        formal_primal::Params{Float64},
        half_widths::Vector{Vector{Float64}},
        fold::AnalyticFold,
        n_points::Int,
        found_poles::Vector{ComplexF64},
    )
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    ρ = fold.pole_ellipse
    a = 0.5 * (ρ + 1.0 / ρ) * half
    b = 0.5 * (ρ - 1.0 / ρ) * half

    if fold.piecewise_coulomb === nothing
        z = ComplexF64[
            let ang = 2.0 * pi * (j + 0.5) / n_points
                x = 0.5 * (ρ * cis(ang) + cis(-ang) / ρ)
                ComplexF64(mid + half * x)
            end
                for j in 0:(n_points - 1)
        ]
        ph = _determinant_phases(spec, formal_primal, half_widths, fold, z, real.(z))
        return _winding_turns(ph)
    end

    pw = fold.piecewise_coulomb
    raw_cuts = Tuple{Float64, Bool}[]
    for (p, is_neutral) in enumerate(pw.pair_is_neutral)
        for s_val in view(pw.splits_cm, p, :)
            if isfinite(s_val) && (mid - a + 1.0e-7) < s_val < (mid + a - 1.0e-7)
                push!(raw_cuts, (s_val, is_neutral))
            end
        end
    end
    sort!(raw_cuts; by = first)

    cuts = Float64[]
    for (c_val, is_neutral) in raw_cuts
        if !isempty(cuts) && abs(c_val - cuts[end]) <= 1.0e-9
            continue
        end
        val = c_val
        if !is_neutral && !isempty(found_poles) && minimum(abs(real(fp) - val) for fp in found_poles) < 5.0e-4
            val = c_val + 2.0e-3
            if minimum(abs(real(fp) - val) for fp in found_poles) < 5.0e-4
                val = c_val - 2.0e-3
            end
        end
        push!(cuts, val)
    end

    edges = vcat([mid - a], cuts, [mid + a])
    n_sub = length(edges) - 1
    pts_per_seg = max(n_points ÷ max(2 * n_sub, 1), 256)
    total_zeros = 0

    for k in 1:n_sub
        x_l, x_r = edges[k], edges[k + 1]
        th_l = acos(clamp((x_l - mid) / a, -1.0, 1.0))
        th_r = acos(clamp((x_r - mid) / a, -1.0, 1.0))
        y_l = b * sin(th_l)
        y_r = b * sin(th_r)

        z_sub = ComplexF64[]
        # Top arc from th_r to th_l (counter-clockwise).
        for i in 0:(pts_per_seg - 1)
            t = th_r + (th_l - th_r) * (i / pts_per_seg)
            push!(z_sub, ComplexF64(mid + a * cos(t), b * sin(t)))
        end
        if y_l > 1.0e-12
            for i in 0:(pts_per_seg - 1)
                y = y_l + (-y_l - y_l) * (i / pts_per_seg)
                push!(z_sub, ComplexF64(x_l, y))
            end
        end
        # Bottom arc from -th_l to -th_r.
        for i in 0:(pts_per_seg - 1)
            t = -th_l + (-th_r + th_l) * (i / pts_per_seg)
            push!(z_sub, ComplexF64(mid + a * cos(t), b * sin(t)))
        end
        if y_r > 1.0e-12
            for i in 0:(pts_per_seg - 1)
                y = -y_r + (y_r + y_r) * (i / pts_per_seg)
                push!(z_sub, ComplexF64(x_r, y))
            end
        end

        ref_sub = fill(0.5 * (x_l + x_r), length(z_sub))
        ph = _determinant_phases(spec, formal_primal, half_widths, fold, z_sub, ref_sub)
        total_zeros += _winding_turns(ph)
    end
    return total_zeros
end

function _remainder_tail(fold::AnalyticFold, remainder::Matrix{Float64})
    coeffs = fold.chebyshev_matrix * remainder
    n_node, n_theta = size(remainder)
    slices = isempty(fold.panel_slices) ? UnitRange{Int}[1:n_node] : fold.panel_slices
    col_scales = Float64[maximum(abs, view(remainder, :, j)) for j in 1:n_theta]
    worst = 0.0
    for sl in slices
        panel_c = view(coeffs, sl, :)
        n_c = size(panel_c, 1)
        tail_n = max(n_c ÷ 4, 1)
        tail_start = n_c - tail_n + 1
        @inbounds for j in 1:n_theta
            sc = col_scales[j]
            sc > 0.0 || continue
            t_sum = 2.0 * sum(abs(panel_c[i, j]) for i in tail_start:n_c)
            rel = t_sum / sc
            rel > worst && (worst = rel)
        end
    end
    return worst
end

"""
    fold_diagnostics(spec::ProblemSpec, params::Params, fold::AnalyticFold; exit_pair_index=1, n_contour=4000) -> FoldDiagnostics

Check pole counts, contour residuals, and remainder truncation of `fold`.
"""
function fold_diagnostics(
        spec::ProblemSpec,
        params::Params,
        fold::AnalyticFold;
        exit_pair_index::Integer = 1,
        n_contour::Integer = 4000,
    )
    ep = Int(exit_pair_index)
    formal = formal_params(spec, _primal_params(params))
    reduced = AnalyticFold(
        fold.window_mev,
        fold.coulomb_window_mev,
        fold.coulomb_root_windows,
        fold.coulomb_coefficients,
        fold.open_pairs,
        fold.thresholds_mev,
        fold.pole_ellipse,
        fold.node_energies_mev,
        fold.chebyshev_matrix,
        fold.fold_weights[1:1, :],
        fold.energies_mev[1:1],
        fold.sigma_mev[1:1],
        fold.theta_deg,
        fold.half_width_deg,
        fold.angle_index[1:1],
        ones(Float64, 1, 1),
        fold.circle_nodes,
        fold.searched,
        fold.windowed,
        fold.n_circles,
        fold.piecewise_coulomb,
        fold.panel_split_energies,
        fold.panel_slices,
        fold.exit_pairs,
        fold.exit_angle_slices,
    )

    parts = _analytic_fold_parts(spec, formal, reduced, ep)
    bstate = _build_broadened_state(spec, formal, fold)

    lo, hi = fold.window_mev[1], fold.window_mev[2]
    ρ = fold.pole_ellipse
    near = Bool[_bernstein_complex(ComplexF64(_fold_scaled(lo, hi, p))) < ρ for p in parts.poles]
    subtracted = Bool[w > 0.0 for w in parts.circles.weight]

    found_poles = ComplexF64[parts.poles[i] for i in eachindex(parts.poles) if near[i]]
    poles_expected = _winding_number(
        spec, formal, bstate.half_widths, fold, Int(n_contour), found_poles
    )
    poles_above_axis = count(i -> near[i] && imag(parts.poles[i]) > _WIDTH_FLOOR_MEV, eachindex(parts.poles))

    search_residual = 0.0
    for i in eachindex(subtracted)
        subtracted[i] || continue
        ratio = parts.last_step[i] / parts.circles.radius[i]
        ratio > search_residual && (search_residual = ratio)
    end

    poles_dropped = fold.n_circles === nothing ? 0 : max(count(subtracted) - fold.n_circles, 0)
    return FoldDiagnostics(
        _remainder_tail(fold, parts.remainder),
        count(near),
        poles_expected,
        poles_above_axis,
        search_residual,
        poles_dropped,
    )
end

"""
    forward_analytic_fold(spec::ProblemSpec, params::Params, fold::AnalyticFold; exit_pair_index=1, unit=:barn)

Compute the analytically folded differential cross section without sampling resonances.
"""
function forward_analytic_fold(
        spec::ProblemSpec,
        params::Params,
        fold::AnalyticFold;
        exit_pair_index::Integer = 1,
        unit::Symbol = :barn,
    )
    parts = _analytic_fold_parts(spec, params, fold, Int(exit_pair_index))
    return parts.folded .* _unit_scale(unit)
end
