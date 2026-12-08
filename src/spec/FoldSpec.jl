# Setup-time structures and quadrature weights for the analytic energy fold.

"""Bernstein ellipse parameter enclosing subtracted poles."""
const POLE_ELLIPSE = 2.2

"""Minimum number of resolution widths from data to entrance threshold."""
const MIN_THRESHOLD_SIGMAS = 6.0

const _CHARGED_BARRIER_CUTOFF = 40.0
const _SAFE_SHIFT_ETA = 35.0

"""
    AnalyticFoldOptions(; tolerance=1e-11, max_degree=96, pad_sigmas=8.0, coulomb_tolerance=1e-11, n_circle=20, kernel_angle_points=15)

Accuracy settings for `build_analytic_fold`.
"""
struct AnalyticFoldOptions
    tolerance::Float64
    max_degree::Int
    pad_sigmas::Float64
    coulomb_tolerance::Float64
    n_circle::Int
    kernel_angle_points::Int

    function AnalyticFoldOptions(;
            tolerance::Real = 1.0e-11,
            max_degree::Integer = 96,
            pad_sigmas::Real = 8.0,
            coulomb_tolerance::Real = 1.0e-11,
            n_circle::Integer = 20,
            kernel_angle_points::Integer = 15,
        )
        return new(
            Float64(tolerance),
            Int(max_degree),
            Float64(pad_sigmas),
            Float64(coulomb_tolerance),
            Int(n_circle),
            Int(kernel_angle_points),
        )
    end
end

"""
    PiecewiseCoulomb

Piecewise complex Coulomb fits across internal thresholds inside a fold window.
`piece_coefficients` has shape `(max_n, 4, n_ell, max_pieces, n_pair)`.
"""
struct PiecewiseCoulomb
    splits_cm::Matrix{Float64}             # (n_pair, n_splits)
    piece_windows::Array{Float64, 3}       # (2, max_pieces, n_pair)
    piece_is_open::Matrix{Float64}         # (max_pieces, n_pair)
    piece_is_linear::Matrix{Float64}       # (max_pieces, n_pair)
    piece_coefficients::Array{Float64, 5}  # (max_n, 4, n_ell, max_pieces, n_pair)
    pair_reduced_mass_mev::Vector{Float64}
    pair_channel_radius_fm::Vector{Float64}
    pair_gamow_scale::Vector{Float64}
    pair_is_neutral::Vector{Bool}
end

"""
    AnalyticFold

Parameter-independent data for one analytic fold group. `coulomb_coefficients`
has shape `(degree + 1, 4, n_ell, n_pair)`.
"""
struct AnalyticFold
    window_mev::Vector{Float64}
    coulomb_window_mev::Vector{Float64}
    coulomb_root_windows::Matrix{Float64}     # (2, n_pair)
    coulomb_coefficients::Array{Float64, 4}   # (deg + 1, 4, n_ell, n_pair)
    open_pairs::Vector{Float64}
    thresholds_mev::Vector{Float64}
    pole_ellipse::Float64
    node_energies_mev::Vector{Float64}
    chebyshev_matrix::Matrix{Float64}
    fold_weights::Matrix{Float64}
    energies_mev::Vector{Float64}
    sigma_mev::Vector{Float64}
    theta_deg::Vector{Float64}
    half_width_deg::Vector{Float64}
    angle_index::Vector{Int}
    node_weight::Matrix{Float64}
    circle_nodes::Vector{ComplexF64}
    searched::Vector{Bool}
    windowed::Bool
    n_circles::Union{Nothing, Int}
    piecewise_coulomb::Union{Nothing, PiecewiseCoulomb}
    panel_split_energies::Union{Nothing, Vector{Float64}}
    panel_slices::Vector{UnitRange{Int}}
    exit_pairs::Vector{Int}
    exit_angle_slices::Vector{UnitRange{Int}}
end

"""
    bernstein_parameter(x)

Parameter of the Bernstein ellipse with foci `+-1` passing through `x`.
"""
function bernstein_parameter(x::Number)
    z = ComplexF64(x)
    root = sqrt(z - 1.0) * sqrt(z + 1.0)
    return max(abs(z + root), abs(z - root))
end

bernstein_parameter(x::AbstractArray) = bernstein_parameter.(x)

function _charged_effective_opening_mev(pair::PairSpec, barrier_cutoff::Float64 = _CHARGED_BARRIER_CUTOFF)
    factor = 2.0 * pi * FINE_STRUCTURE_CONSTANT * pair.charge_product / barrier_cutoff
    return 0.5 * pair.reduced_mass_mev * factor * factor
end

function _fold_coulomb_table(
        pair::PairSpec,
        energies_mev::AbstractVector{Float64},
        n_ell::Int;
        gamow_subtract::Bool = false,
    )
    ne = length(energies_mev)
    table = zeros(Float64, ne, n_ell, 4)
    scale = FINE_STRUCTURE_CONSTANT * pair.charge_product * pair.reduced_mass_mev
    for (i, energy) in enumerate(energies_mev)
        k = sqrt(2.0 * pair.reduced_mass_mev * abs(energy)) / HBAR_C_MEV_FM
        eta = scale / (HBAR_C_MEV_FM * k)
        rho = k * pair.channel_radius_fm
        if energy < 0.0
            for ell in 0:(n_ell - 1)
                table[i, ell + 1, 2] = closed_channel_shift_function(rho, eta, ell)
            end
            continue
        end
        f, g, fp, gp = coulomb_functions(rho, eta, 0.0, n_ell)
        denom = f .^ 2 .+ g .^ 2
        table[i, :, 1] = log.(rho ./ denom) .+ (gamow_subtract ? 2.0 * pi * eta : 0.0)
        table[i, :, 2] = rho .* (f .* fp .+ g .* gp) ./ denom
        table[i, :, 3] = atan.(f, g)
        if n_ell >= 2
            table[i, 2:n_ell, 4] = cumsum(atan.(eta ./ (1:(n_ell - 1))))
        end
    end
    _unwrap_phase_cols!(table, 3)
    return table
end

function _safe_closed_shift_table(
        pair::PairSpec, own_energies_mev::AbstractVector{Float64}, n_ell::Int
    )
    d_safe = 0.5 * pair.reduced_mass_mev * (FINE_STRUCTURE_CONSTANT * pair.charge_product / _SAFE_SHIFT_ETA)^2
    scale = FINE_STRUCTURE_CONSTANT * pair.charge_product * pair.reduced_mass_mev

    function shift_at_safe(own::Float64)
        k = sqrt(2.0 * pair.reduced_mass_mev * abs(own)) / HBAR_C_MEV_FM
        eta = scale / (HBAR_C_MEV_FM * k)
        rho = k * pair.channel_radius_fm
        if own < 0.0
            return Float64[closed_channel_shift_function(rho, eta, ell) for ell in 0:(n_ell - 1)]
        end
        f, g, fp, gp = coulomb_functions(rho, eta, 0.0, n_ell)
        return rho .* (f .* fp .+ g .* gp) ./ (f .^ 2 .+ g .^ 2)
    end

    ne = length(own_energies_mev)
    table = zeros(Float64, ne, n_ell, 4)
    near_mask = abs.(own_energies_mev) .< d_safe
    bridge_poly = nothing
    if any(near_mask)
        sample_x = [-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0]
        sample_y = reduce(vcat, transpose(shift_at_safe(s * d_safe)) for s in sample_x)
        bridge_poly = _chebfit(sample_x ./ 4.0, sample_y, 7)
    end
    for (i, own) in enumerate(own_energies_mev)
        if near_mask[i]
            val = _chebval([own / (4.0 * d_safe)], bridge_poly::Matrix{Float64})
            table[i, :, 2] = vec(val[1, :])
        else
            table[i, :, 2] = shift_at_safe(own)
        end
    end
    return table
end

function _fit_coulomb(
        pair::PairSpec,
        threshold_mev::Float64,
        window::Tuple{Float64, Float64},
        n_ell::Int,
        tolerance::Float64;
        gamow_subtract::Bool = false,
    )
    is_open = threshold_mev < window[1]
    own = abs.([window[1], window[2]] .- threshold_mev)
    root_window = sort!(sqrt.(own))
    mid = 0.5 * (root_window[1] + root_window[2])
    half = 0.5 * (root_window[2] - root_window[1])

    function eval_table(x::AbstractVector{Float64})
        own_e = (mid .+ half .* x) .^ 2
        return _fold_coulomb_table(
            pair,
            is_open ? own_e : -own_e,
            n_ell;
            gamow_subtract = gamow_subtract && is_open,
        )
    end

    held_out = collect(range(-0.97, 0.98; length = 9))
    reference = eval_table(held_out)
    best_err = Inf
    for degree in (12, 18, 26, 38, 56)
        n = degree + 1
        x = reverse([cos(pi * (j + 0.5) / n) for j in 0:(n - 1)])
        tbl = eval_table(x)
        y_mat = reshape(tbl, n, n_ell * 4)
        coeffs_2d = _chebfit(x, y_mat, degree)
        fitted_2d = _chebval(held_out, coeffs_2d)
        fitted = reshape(fitted_2d, size(reference))

        err = abs.(fitted .- reference)
        turns = 2.0 * pi .* round.((fitted[:, :, 3] .- reference[:, :, 3]) ./ (2.0 * pi))
        err[:, :, 3] = abs.((fitted[:, :, 3] .- reference[:, :, 3]) .- turns)
        err[:, :, 2] ./= max.(1.0, abs.(reference[:, :, 2]))
        best_err = maximum(err)
        if best_err <= tolerance
            raw = reshape(coeffs_2d, n, n_ell, 4)
            return root_window, permutedims(raw, (1, 3, 2))
        end
    end
    throw(
        ArgumentError(
            "Coulomb functions could not be fitted on [$(window[1]), $(window[2])] MeV to $(tolerance) (best error $(best_err)): use quadrature fold"
        )
    )
end

function _fit_linear_closed_coulomb(
        pair::PairSpec,
        threshold_mev::Float64,
        window::Tuple{Float64, Float64},
        n_ell::Int,
        tolerance::Float64,
    )
    lo, hi = window
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    eval_table(x) = _safe_closed_shift_table(pair, mid .+ half .* x .- threshold_mev, n_ell)

    held_out = collect(range(-0.97, 0.98; length = 9))
    reference = eval_table(held_out)
    best_err = Inf
    for degree in (12, 18, 26, 38, 56, 72)
        n = degree + 1
        x = reverse([cos(pi * (j + 0.5) / n) for j in 0:(n - 1)])
        tbl = eval_table(x)
        coeffs_2d = _chebfit(x, reshape(tbl, n, n_ell * 4), degree)
        fitted = reshape(_chebval(held_out, coeffs_2d), size(reference))
        err = abs.(fitted[:, :, 2] .- reference[:, :, 2]) ./ max.(1.0, abs.(reference[:, :, 2]))
        best_err = maximum(err)
        if best_err <= tolerance
            raw = reshape(coeffs_2d, n, n_ell, 4)
            return [lo, hi], permutedims(raw, (1, 3, 2))
        end
    end
    throw(
        ArgumentError(
            "closed-channel shift could not be fitted across threshold $(threshold_mev) MeV on [$(lo), $(hi)] MeV to $(tolerance) (best error $(best_err)): use quadrature fold"
        )
    )
end

function _fit_closed_coulomb_pieces(
        pair::PairSpec,
        threshold_mev::Float64,
        lo::Float64,
        hi::Float64,
        d_eff::Float64,
        n_ell::Int,
        tolerance::Float64,
    )
    try
        win, coef = _fit_linear_closed_coulomb(pair, threshold_mev, (lo, hi), n_ell, tolerance)
        return [(win, coef, 1.0)], Float64[]
    catch err
        err isa ArgumentError || rethrow()
        gap = threshold_mev - lo
        delta = min(0.05 * gap, max(40.0 * d_eff, 0.01 * gap))
        e_cl = threshold_mev - delta
        ov_cl = 0.25 * delta
        rw, cf_a = _fit_coulomb(pair, threshold_mev, (lo, e_cl + ov_cl), n_ell, tolerance)
        lw, cf_b = _fit_linear_closed_coulomb(pair, threshold_mev, (e_cl - ov_cl, hi), n_ell, tolerance)
        return [(rw, cf_a, 0.0), (lw, cf_b, 1.0)], Float64[e_cl]
    end
end

function _fit_open_coulomb_pieces(
        pair::PairSpec,
        threshold_mev::Float64,
        lo::Float64,
        hi::Float64,
        n_ell::Int,
        tolerance::Float64,
    )
    try
        return [_fit_coulomb(pair, threshold_mev, (lo, hi), n_ell, tolerance; gamow_subtract = true)], Float64[]
    catch err
        err isa ArgumentError || rethrow()
        u_lo = sqrt(lo - threshold_mev)
        u_hi = sqrt(hi - threshold_mev)
        u_mid = sqrt(u_lo * u_hi)
        u_ov = 0.2 * (u_mid - u_lo)
        e_mid = threshold_mev + u_mid * u_mid
        e_mid_lo = threshold_mev + (u_mid - u_ov)^2
        e_mid_hi = threshold_mev + (u_mid + u_ov)^2
        fit_a = _fit_coulomb(pair, threshold_mev, (lo, e_mid_hi), n_ell, tolerance; gamow_subtract = true)
        fit_b = _fit_coulomb(pair, threshold_mev, (e_mid_lo, hi), n_ell, tolerance; gamow_subtract = true)
        return [fit_a, fit_b], Float64[e_mid]
    end
end

function _build_piecewise_coulomb(
        spec::ProblemSpec,
        thresholds::Vector{Float64},
        coulomb_lo::Float64,
        coulomb_hi::Float64,
        n_ell::Int,
        tolerance::Float64,
    )
    n_pair = length(spec.pairs)
    pair_pieces = Vector{Vector{Tuple{Vector{Float64}, Array{Float64, 3}, Float64, Float64}}}()
    pair_splits = Vector{Vector{Float64}}()
    pair_is_neutral = Bool[]
    all_splits = Tuple{Float64, String}[]

    for (pair, thr) in zip(spec.pairs, thresholds)
        is_neutral = pair.charge_product == 0
        push!(pair_is_neutral, is_neutral)
        if is_neutral
            dummy_win = [coulomb_lo, coulomb_hi]
            dummy_coef = zeros(Float64, 1, 4, n_ell)
            if coulomb_lo < thr < coulomb_hi
                push!(pair_pieces, [(dummy_win, dummy_coef, 0.0, 1.0), (dummy_win, dummy_coef, 1.0, 1.0)])
                push!(pair_splits, [thr])
                push!(all_splits, (thr, "neutral"))
            else
                is_op = thr < coulomb_lo ? 1.0 : 0.0
                push!(pair_pieces, [(dummy_win, dummy_coef, is_op, 1.0)])
                push!(pair_splits, Float64[])
            end
            continue
        end

        if thr <= coulomb_lo || thr >= coulomb_hi
            is_op = thr <= coulomb_lo ? 1.0 : 0.0
            rw, cf = _fit_coulomb(
                pair, thr, (coulomb_lo, coulomb_hi), n_ell, tolerance; gamow_subtract = true
            )
            push!(pair_pieces, [(rw, cf, is_op, 0.0)])
            push!(pair_splits, Float64[])
            continue
        end

        d_eff = _charged_effective_opening_mev(pair)
        t_eff = thr + d_eff
        if t_eff >= coulomb_hi
            closed_fits, cl_splits = _fit_closed_coulomb_pieces(
                pair, thr, coulomb_lo, coulomb_hi, d_eff, n_ell, tolerance
            )
            push!(pair_pieces, [(w, c, 0.0, is_ln) for (w, c, is_ln) in closed_fits])
            push!(pair_splits, cl_splits)
            for sp_e in cl_splits
                push!(all_splits, (sp_e, "charged"))
            end
            continue
        end

        ov = min(0.35 * d_eff, 0.25 * (coulomb_hi - t_eff))
        p0_hi = min(coulomb_hi, t_eff + ov)
        p1_lo = max(thr + 0.1 * d_eff, t_eff - ov)
        closed_fits, cl_splits = _fit_closed_coulomb_pieces(
            pair, thr, coulomb_lo, p0_hi, d_eff, n_ell, tolerance
        )
        open_fits, extra_mids = _fit_open_coulomb_pieces(
            pair, thr, p1_lo, coulomb_hi, n_ell, tolerance
        )
        pieces = Tuple{Vector{Float64}, Array{Float64, 3}, Float64, Float64}[
            (w, c, 0.0, is_ln) for (w, c, is_ln) in closed_fits
        ]
        for (rw, cf) in open_fits
            push!(pieces, (rw, cf, 1.0, 0.0))
        end
        splits = vcat(cl_splits, [t_eff], extra_mids)
        push!(pair_pieces, pieces)
        push!(pair_splits, splits)
        for sp_e in splits
            push!(all_splits, (sp_e, "charged"))
        end
    end

    max_pieces = maximum(length(p) for p in pair_pieces)
    max_n = maximum(size(cf, 1) for plist in pair_pieces for (_, cf, _, _) in plist)
    n_splits = max(max_pieces - 1, 1)

    splits_arr = fill(Inf, n_pair, n_splits)
    windows_arr = zeros(Float64, 2, max_pieces, n_pair)
    is_open_arr = zeros(Float64, max_pieces, n_pair)
    is_lin_arr = zeros(Float64, max_pieces, n_pair)
    coefs_arr = zeros(Float64, max_n, 4, n_ell, max_pieces, n_pair)

    for (i, (plist, slist)) in enumerate(zip(pair_pieces, pair_splits))
        for (k, sp_e) in enumerate(slist)
            splits_arr[i, k] = sp_e
        end
        for (j, (win, cf, is_op, is_ln)) in enumerate(plist)
            windows_arr[:, j, i] = win
            is_open_arr[j, i] = is_op
            is_lin_arr[j, i] = is_ln
            coefs_arr[1:size(cf, 1), :, :, j, i] = cf
        end
        last_win, last_cf, last_op, last_ln = plist[end]
        for j in (length(plist) + 1):max_pieces
            windows_arr[:, j, i] = last_win
            is_open_arr[j, i] = last_op
            is_lin_arr[j, i] = last_ln
            coefs_arr[1:size(last_cf, 1), :, :, j, i] = last_cf
        end
    end

    pw = PiecewiseCoulomb(
        splits_arr,
        windows_arr,
        is_open_arr,
        is_lin_arr,
        coefs_arr,
        Float64[p.reduced_mass_mev for p in spec.pairs],
        Float64[p.channel_radius_fm for p in spec.pairs],
        Float64[
            2.0 * pi * FINE_STRUCTURE_CONSTANT * p.charge_product * sqrt(0.5 * p.reduced_mass_mev)
                for p in spec.pairs
        ],
        pair_is_neutral,
    )
    return pw, all_splits
end

function _interpolant_fold(
        nodes::AbstractVector{Float64},
        degree::Int,
        x::AbstractVector{Float64},
        s::AbstractVector{Float64},
    )
    n = degree + 1
    vander = _chebvander(nodes, degree) # (n, n)
    cheb_mat = (2.0 / n) .* Matrix(transpose(vander))
    cheb_mat[1, :] .*= 0.5
    t, w = gauss_hermite_prob(degree ÷ 2 + 1)
    points = x .+ s * transpose(t) # (n_q, n_herm)
    n_q, n_h = size(points)
    folded_basis = Matrix{Float64}(undef, n_q, n)
    for i in 1:n_q
        V = _chebvander(vec(points[i, :]), degree) # (n_h, n)
        folded_basis[i, :] = vec(transpose(w) * V)
    end
    return cheb_mat, folded_basis * cheb_mat
end

function _panel_fold_weights(
        panel_lo::Float64,
        panel_hi::Float64,
        degree::Int,
        query_e::Vector{Float64},
        query_sigma::Vector{Float64};
        root_side::Union{Nothing, String} = nothing,
        include_right_edge::Bool = false,
    )
    n = degree + 1
    nodes_x = [cos(pi * (j + 0.5) / n) for j in 0:(n - 1)]
    vander = _chebvander(nodes_x, degree)
    cheb_mat = (2.0 / n) .* Matrix(transpose(vander))
    cheb_mat[1, :] .*= 0.5

    u_max = sqrt(panel_hi - panel_lo)
    mid = 0.5 * (panel_lo + panel_hi)
    half = 0.5 * (panel_hi - panel_lo)
    nodes_e = if root_side === nothing
        mid .+ half .* nodes_x
    elseif root_side == "left"
        u = 0.5 * u_max .* (1.0 .+ nodes_x)
        panel_lo .+ u .^ 2
    else
        u = 0.5 * u_max .* (1.0 .+ nodes_x)
        panel_hi .- u .^ 2
    end

    n_gl = max(64, degree + 16)
    gl_x, gl_w = gauss_legendre(n_gl)
    n_q = length(query_e)
    moments = zeros(Float64, n_q, n)

    for i in 1:n_q
        ee = query_e[i]
        ss = query_sigma[i]
        if ss == 0.0
            inside = include_right_edge ? (panel_lo <= ee <= panel_hi) : (panel_lo <= ee < panel_hi)
            if inside
                xi = if root_side === nothing
                    (ee - mid) / half
                elseif root_side == "left"
                    2.0 * sqrt(max(ee - panel_lo, 0.0)) / u_max - 1.0
                else
                    2.0 * sqrt(max(panel_hi - ee, 0.0)) / u_max - 1.0
                end
                moments[i, :] = vec(_chebvander([xi], degree))
            end
        else
            a = max(panel_lo, ee - 9.0 * ss)
            b = min(panel_hi, ee + 9.0 * ss)
            b > a || continue
            pts, wts, xi_p = if root_side === nothing
                m_int, h_int = 0.5 * (a + b), 0.5 * (b - a)
                p = m_int .+ h_int .* gl_x
                p, h_int .* gl_w, (p .- mid) ./ half
            elseif root_side == "left"
                ua, ub = sqrt(max(a - panel_lo, 0.0)), sqrt(max(b - panel_lo, 0.0))
                m_u, h_u = 0.5 * (ua + ub), 0.5 * (ub - ua)
                u_pts = m_u .+ h_u .* gl_x
                panel_lo .+ u_pts .^ 2, (2.0 .* u_pts) .* (h_u .* gl_w), 2.0 .* u_pts ./ u_max .- 1.0
            else
                ua, ub = sqrt(max(panel_hi - b, 0.0)), sqrt(max(panel_hi - a, 0.0))
                m_u, h_u = 0.5 * (ua + ub), 0.5 * (ub - ua)
                u_pts = m_u .+ h_u .* gl_x
                panel_hi .- u_pts .^ 2, (2.0 .* u_pts) .* (h_u .* gl_w), 2.0 .* u_pts ./ u_max .- 1.0
            end
            gauss = (1.0 / (sqrt(2.0 * pi) * ss)) .* exp.(-0.5 .* ((pts .- ee) ./ ss) .^ 2)
            basis = _chebvander(xi_p, degree)
            moments[i, :] = vec(transpose(gauss .* wts) * basis)
        end
    end
    return nodes_e, cheb_mat, moments * cheb_mat
end

function _panel_degree(
        panel_lo::Float64,
        panel_hi::Float64,
        window_lo::Float64,
        window_hi::Float64,
        ellipse::Float64,
        external_thresholds::Vector{Float64},
        opts::AnalyticFoldOptions;
        is_root::Bool,
    )
    m_k, h_k = 0.5 * (panel_lo + panel_hi), 0.5 * (panel_hi - panel_lo)
    w_mid, w_half = 0.5 * (window_lo + window_hi), 0.5 * (window_hi - window_lo)
    angles = [2.0 * pi * j / 64 for j in 0:63]
    ell_pts = [w_mid + w_half * 0.5 * (ellipse * cis(a) + cis(-a) / ellipse) for a in angles]
    rho_ext = minimum(bernstein_parameter.((external_thresholds .- m_k) ./ h_k))
    rho_ell = minimum(bernstein_parameter.((ell_pts .- m_k) ./ h_k))
    rho = min(rho_ext, rho_ell, POLE_ELLIPSE)
    rho <= 1.0 + 1.0e-12 && throw(
        ArgumentError(
            "analytic fold panel [$(panel_lo), $(panel_hi)] MeV lies too close to an external threshold"
        )
    )
    deg = ceil(Int, log(1.0 / opts.tolerance) / log(rho))
    floor_deg = is_root ? 32 : 24
    deg = max(8 * ceil(Int, deg / 8), floor_deg)
    deg > opts.max_degree && throw(
        ArgumentError(
            "analytic fold needs remainder degree $(deg) (> max_degree=$(opts.max_degree)) on panel [$(panel_lo), $(panel_hi)] MeV"
        )
    )
    return deg
end

function _bound_ellipse_to_coulomb(
        pw::PiecewiseCoulomb,
        thresholds::Vector{Float64},
        lo::Float64,
        hi::Float64,
        ellipse::Float64;
        tail_limit::Float64 = 2.0,
    )
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    angles = collect(range(0.0, pi; length = 33))
    max_pieces, n_pair = size(pw.piece_is_open)

    piece_deg = zeros(Int, max_pieces, n_pair)
    piece_tail = zeros(Float64, max_pieces, n_pair)
    for p in 1:n_pair
        pw.pair_is_neutral[p] && continue
        for j in 1:max_pieces
            cf = view(pw.piece_coefficients, :, 1:2, :, j, p) # (max_n, 2, n_ell)
            max_n = size(cf, 1)
            nz = [n for n in 1:max_n if maximum(abs, view(cf, n, :, :)) > 0.0]
            isempty(nz) && continue
            d = nz[end] - 1
            piece_deg[j, p] = d
            piece_tail[j, p] = maximum(abs, view(cf, max(d, 1):(d + 1), :, :))
        end
    end

    function ok(rho::Float64)
        a = 0.5 * (rho + 1.0 / rho) * half
        b = 0.5 * (rho - 1.0 / rho) * half
        z_ell = [mid + a * cos(ang) + im * b * sin(ang) for ang in angles]
        for p in 1:n_pair
            pw.pair_is_neutral[p] && continue
            thr = thresholds[p]
            splits = sort!([s for s in pw.splits_cm[p, :] if isfinite(s) && (mid - a) < s < (mid + a)])
            edges = vcat([mid - a], splits, [mid + a])
            for idx in 1:(length(edges) - 1)
                x_l, x_r = edges[idx], edges[idx + 1]
                xm = 0.5 * (x_l + x_r)
                j = count(s -> xm >= s, pw.splits_cm[p, :]) + 1
                d = piece_deg[j, p]
                tail = piece_tail[j, p]
                (d == 0 || tail == 0.0) && continue

                pts = ComplexF64[]
                for z in z_ell
                    if x_l - 1.0e-12 <= real(z) <= x_r + 1.0e-12
                        push!(pts, z)
                    end
                end
                for x_edge in (x_l, x_r)
                    if (mid - a + 1.0e-9) < x_edge < (mid + a - 1.0e-9)
                        y_max = b * sqrt(max(0.0, 1.0 - ((x_edge - mid) / a)^2))
                        for yv in range(0.0, y_max; length = 9)
                            push!(pts, ComplexF64(x_edge, yv))
                        end
                    end
                end
                isempty(pts) && continue

                w_lo, w_hi = pw.piece_windows[1, j, p], pw.piece_windows[2, j, p]
                is_lin = pw.piece_is_linear[j, p] > 0.0
                sign_v = pw.piece_is_open[j, p] > 0.0 ? 1.0 : -1.0
                rho_max = 0.0
                for z in pts
                    xz = is_lin ? (2.0 * z - w_lo - w_hi) / (w_hi - w_lo) :
                        (2.0 * sqrt(sign_v * (z - thr)) - w_lo - w_hi) / (w_hi - w_lo)
                    rho_max = max(rho_max, bernstein_parameter(xz))
                end
                if d * log(max(rho_max, 1.0)) + log(0.5 * tail) > log(tail_limit)
                    return false
                end
            end
        end
        return true
    end

    ok(ellipse) && return ellipse
    lo_r, hi_r = 1.02, ellipse
    for _ in 1:14
        mid_r = 0.5 * (lo_r + hi_r)
        if ok(mid_r)
            lo_r = mid_r
        else
            hi_r = mid_r
        end
    end
    return lo_r
end

function _build_panel_layout(lo::Float64, hi::Float64, splits::Vector{Tuple{Float64, String}})
    inside = sort!([(e, k) for (e, k) in splits if lo + 1.0e-12 < e < hi - 1.0e-12]; by = first)
    dedup = Tuple{Float64, String}[]
    for (e, k) in inside
        if !isempty(dedup) && abs(e - dedup[end][1]) <= 1.0e-12
            if k == "neutral"
                dedup[end] = (dedup[end][1], "neutral")
            end
        else
            push!(dedup, (e, k))
        end
    end
    edges = vcat([(lo, "edge")], dedup, [(hi, "edge")])
    panels = Tuple{Float64, Float64, Union{Nothing, String}}[]
    split_energies = Float64[e for (e, _) in dedup]
    for i in 1:(length(edges) - 1)
        a, ka = edges[i]
        b, kb = edges[i + 1]
        if ka == "neutral" && kb == "neutral"
            mid = 0.5 * (a + b)
            push!(panels, (a, mid, "left"))
            push!(panels, (mid, b, "right"))
        elseif ka == "neutral"
            push!(panels, (a, b, "left"))
        elseif kb == "neutral"
            push!(panels, (a, b, "right"))
        else
            push!(panels, (a, b, nothing))
        end
    end
    return panels, split_energies
end

struct _FoldWindow
    lo::Float64
    hi::Float64
    thresholds::Vector{Float64}
    external_thresholds::Vector{Float64}
    internal_indices::Vector{Int}
    ellipse::Float64
    degree::Int
    total_nodes::Int
end

function _fold_window(
        spec::ProblemSpec,
        energies::Vector{Float64},
        sigma::Vector{Float64},
        opts::AnalyticFoldOptions,
    )
    s0 = spec.pairs[1].separation_energy_mev
    thresholds = Float64[p.separation_energy_mev - s0 for p in spec.pairs]

    if minimum(energies) <= 0.0 || any(energies .<= MIN_THRESHOLD_SIGMAS .* sigma)
        throw(
            ArgumentError(
                "entrance threshold at 0 MeV (c.m.) lies within $(MIN_THRESHOLD_SIGMAS) resolutions of the data; use fold=:quadrature"
            )
        )
    end

    e_max = maximum(energies)
    pad = max.(opts.pad_sigmas .* sigma, 1.0e-3 * e_max)
    lo = max(minimum(energies .- pad), 0.2 * minimum(energies))
    hi = maximum(energies .+ pad)

    internal_indices = Int[]
    external_list = Float64[0.0]
    for idx in 2:length(spec.pairs)
        thr = thresholds[idx]
        if lo < thr < hi
            push!(internal_indices, idx)
        else
            push!(external_list, thr)
            if thr <= lo
                lo = max(lo, thr + 0.2 * (minimum(energies) - thr))
            else
                hi = min(hi, thr - 0.2 * (thr - maximum(energies)))
            end
        end
    end

    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    rho = minimum(bernstein_parameter.((external_list .- mid) ./ half))
    ellipse = min(POLE_ELLIPSE, 1.0 + 0.8 * (rho - 1.0))

    if isempty(internal_indices)
        deg = ceil(Int, log(1.0 / opts.tolerance) / log(min(rho, POLE_ELLIPSE)))
        deg = max(8 * ceil(Int, deg / 8), 16)
        deg > opts.max_degree && throw(
            ArgumentError(
                "analytic fold needs remainder degree $(deg) (> max_degree=$(opts.max_degree)) on [$(lo), $(hi)] MeV; use fold=:quadrature"
            )
        )
        return _FoldWindow(lo, hi, thresholds, external_list, Int[], ellipse, deg, deg + 1)
    end

    est_splits = Tuple{Float64, String}[]
    for idx in internal_indices
        pair = spec.pairs[idx]
        thr = thresholds[idx]
        if pair.charge_product == 0
            push!(est_splits, (thr, "neutral"))
        else
            t_eff = thr + _charged_effective_opening_mev(pair)
            if lo < t_eff < hi
                push!(est_splits, (t_eff, "charged"))
            end
        end
    end
    panels, _ = _build_panel_layout(lo, hi, est_splits)
    degs = [
        _panel_degree(p_lo, p_hi, lo, hi, ellipse, external_list, opts; is_root = (rs !== nothing))
            for (p_lo, p_hi, rs) in panels
    ]
    return _FoldWindow(
        lo,
        hi,
        thresholds,
        external_list,
        internal_indices,
        ellipse,
        maximum(degs),
        sum(d + 1 for d in degs),
    )
end

function _kernel_rows(
        energies::Vector{Float64},
        theta::Vector{Float64},
        sigma::Vector{Float64},
        width::Vector{Float64},
        exit_pair_rows::Union{Nothing, Vector{Int}},
        angle_sigma_deg,
        correlation,
        opts::AnalyticFoldOptions,
    )
    n = length(energies)
    if angle_sigma_deg === nothing
        corr_v = correlation isa Real ? [Float64(correlation)] : Float64.(collect(correlation))
        any(!=(0.0), corr_v) && throw(ArgumentError("correlation needs angle_sigma_deg"))
        return energies, theta, sigma, width, exit_pair_rows, ones(Float64, n, 1)
    end
    to_vec(x) = x isa Real ? [Float64(x)] : Float64.(collect(x))
    as_v = to_vec(angle_sigma_deg)
    cr_v = to_vec(correlation)
    for v in (as_v, cr_v)
        (length(v) == 1 || length(v) == n) || throw(ArgumentError("angle_sigma_deg/correlation cannot broadcast to $(n)"))
    end
    sigma_theta = length(as_v) == 1 ? fill(as_v[1], n) : as_v
    rho = length(cr_v) == 1 ? fill(cr_v[1], n) : cr_v

    any(x -> x < 0.0, sigma_theta) && throw(ArgumentError("angle_sigma_deg must be non-negative"))
    any(x -> abs(x) > 1.0, rho) && throw(ArgumentError("correlation must be in [-1, 1]"))
    opts.kernel_angle_points >= 1 || throw(ArgumentError("kernel_angle_points must be positive"))

    u, w_node = gauss_hermite_prob(opts.kernel_angle_points)
    nq = length(u)
    node_e = Matrix{Float64}(undef, n, nq)
    node_t = Matrix{Float64}(undef, n, nq)
    sig_out = Matrix{Float64}(undef, n, nq)
    wd_out = Matrix{Float64}(undef, n, nq)
    ep_out = exit_pair_rows === nothing ? nothing : Int[]
    node_weight = repeat(transpose(w_node), n, 1)

    for i in 1:n
        s_eff = sigma[i] * sqrt(1.0 - rho[i]^2)
        for j in 1:nq
            node_e[i, j] = energies[i] + (rho[i] * sigma[i]) * u[j]
            th = abs(theta[i] + sigma_theta[i] * u[j])
            node_t[i, j] = th > 180.0 ? 360.0 - th : th
            sig_out[i, j] = s_eff
            wd_out[i, j] = width[i]
        end
    end

    # Flatten row-major: the nq nodes of point i are contiguous, at rows (i - 1) * nq .+ (1:nq).
    # The fold reduction in model/ sums each such block back to its measured point.
    flat_e = [node_e[i, j] for i in 1:n for j in 1:nq]
    flat_t = [node_t[i, j] for i in 1:n for j in 1:nq]
    flat_s = [sig_out[i, j] for i in 1:n for j in 1:nq]
    flat_w = [wd_out[i, j] for i in 1:n for j in 1:nq]
    if exit_pair_rows !== nothing
        ep_out = [exit_pair_rows[i] for i in 1:n for _ in 1:nq]
    end
    return flat_e, flat_t, flat_s, flat_w, ep_out, node_weight
end

function _unique_angle_pairs(theta::AbstractVector{Float64}, width::AbstractVector{Float64})
    seen = Dict{Tuple{Float64, Float64}, Int}()
    pairs = Tuple{Float64, Float64}[]
    for (t, w) in zip(theta, width)
        k = (t, w)
        if !haskey(seen, k)
            seen[k] = 1
            push!(pairs, k)
        end
    end
    sort!(pairs)
    idx_map = Dict(k => i for (i, k) in enumerate(pairs))
    inv_idx = Int[idx_map[(t, w)] for (t, w) in zip(theta, width)]
    return Float64[p[1] for p in pairs], Float64[p[2] for p in pairs], inv_idx
end

function _deduplicate_angles(
        theta::Vector{Float64},
        width::Vector{Float64},
        exit_pair_rows::Union{Nothing, Vector{Int}},
    )
    if exit_pair_rows === nothing
        th_u, wd_u, ang_idx = _unique_angle_pairs(theta, width)
        return th_u, wd_u, ang_idx, Int[], UnitRange{Int}[]
    end
    unique_eps = sort!(unique(exit_pair_rows))
    th_parts = Float64[]
    wd_parts = Float64[]
    ang_idx_out = Vector{Int}(undef, length(theta))
    slices = UnitRange{Int}[]
    offset = 0
    for ep in unique_eps
        mask_idx = [i for (i, v) in enumerate(exit_pair_rows) if v == ep]
        th_u, wd_u, local_idx = _unique_angle_pairs(theta[mask_idx], width[mask_idx])
        append!(th_parts, th_u)
        append!(wd_parts, wd_u)
        for (pos, orig_i) in enumerate(mask_idx)
            ang_idx_out[orig_i] = local_idx[pos] + offset
        end
        push!(slices, (offset + 1):(offset + length(th_u)))
        offset += length(th_u)
    end
    return th_parts, wd_parts, ang_idx_out, unique_eps, slices
end

"""
    build_analytic_fold(spec::ProblemSpec, energies_mev, theta_deg, sigma_mev; half_width_deg=nothing, angle_sigma_deg=nothing, correlation=0.0, exit_pair_index=nothing, options=AnalyticFoldOptions()) -> AnalyticFold

Build the parameter-independent half of an analytic energy fold group.
"""
function build_analytic_fold(
        spec::ProblemSpec,
        energies_mev,
        theta_deg,
        sigma_mev;
        half_width_deg = nothing,
        angle_sigma_deg = nothing,
        correlation = 0.0,
        exit_pair_index = nothing,
        options::AnalyticFoldOptions = AnalyticFoldOptions(),
    )
    to_vec(x) = x isa Real ? [Float64(x)] : Float64.(collect(x))
    e_in = to_vec(energies_mev)
    th_in = to_vec(theta_deg)
    sg_in = to_vec(sigma_mev)
    wd_in = half_width_deg === nothing ? [0.0] : to_vec(half_width_deg)

    n = max(length(e_in), length(th_in), length(sg_in), length(wd_in))
    n >= 1 || throw(ArgumentError("energies_mev must be a scalar or non-empty 1-D array"))
    for (name, arr) in (
            ("energies_mev", energies_mev),
            ("theta_deg", theta_deg),
            ("sigma_mev", sigma_mev),
        )
        arr isa AbstractArray && ndims(arr) != 1 && ndims(arr) != 0 &&
            throw(ArgumentError("$(name) must be a scalar or non-empty 1-D array"))
    end
    for v in (e_in, th_in, sg_in, wd_in)
        (length(v) == 1 || length(v) == n) || throw(ArgumentError("input arrays cannot broadcast to $(n)"))
    end
    bcast(v) = length(v) == 1 ? fill(v[1], n) : v
    energies = bcast(e_in)
    theta = bcast(th_in)
    sigma = bcast(sg_in)
    width = bcast(wd_in)

    any(x -> x < 0.0, sigma) && throw(ArgumentError("sigma_mev must be non-negative"))
    any(x -> x < 0.0, width) && throw(ArgumentError("half_width_deg must be non-negative"))

    ep_rows = if exit_pair_index === nothing
        nothing
    else
        ev = exit_pair_index isa Integer ? [Int(exit_pair_index)] : Int.(collect(exit_pair_index))
        (length(ev) == 1 || length(ev) == n) || throw(ArgumentError("exit_pair_index cannot broadcast to $(n)"))
        out = length(ev) == 1 ? fill(ev[1], n) : ev
        any(v -> v < 1 || v > length(spec.pairs), out) &&
            throw(ArgumentError("exit_pair_index out of range for spec.pairs"))
        out
    end

    check_acceptance_window(theta, width)
    energies, theta, sigma, width, ep_rows, node_weight = _kernel_rows(
        energies, theta, sigma, width, ep_rows, angle_sigma_deg, correlation, options
    )

    win = _fold_window(spec, energies, sigma, options)
    lo, hi, thresholds = win.lo, win.hi, win.thresholds
    ellipse, degree = win.ellipse, win.degree
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    reach = 0.5 * (ellipse + 1.0 / ellipse) * half
    coulomb_lo, coulomb_hi = mid - reach, mid + reach
    n_ell = 1 + maximum(ell for s in spec.sectors for ell in s.ells)

    check_acceptance_window(theta, width)
    theta_u, width_u, angle_index, unique_eps, exit_slices = _deduplicate_angles(theta, width, ep_rows)
    circle_nodes = ComplexF64[cis(2.0 * pi * (j + 0.5) / options.n_circle) for j in 0:(options.n_circle - 1)]

    n_pair = length(spec.pairs)
    if isempty(win.internal_indices)
        fits = [
            _fit_coulomb(pair, thr, (coulomb_lo, coulomb_hi), n_ell, options.coulomb_tolerance)
                for (pair, thr) in zip(spec.pairs, thresholds)
        ]
        max_n = maximum(size(cf, 1) for (_, cf) in fits)
        coeffs = zeros(Float64, max_n, 4, n_ell, n_pair)
        root_wins = Matrix{Float64}(undef, 2, n_pair)
        for (i, (rw, cf)) in enumerate(fits)
            root_wins[:, i] = rw
            coeffs[1:size(cf, 1), :, :, i] = cf
        end

        n_pts = degree + 1
        nodes = [cos(pi * (j + 0.5) / n_pts) for j in 0:(n_pts - 1)]
        cheb_mat, fold_weights = _interpolant_fold(nodes, degree, (energies .- mid) ./ half, sigma ./ half)
        return AnalyticFold(
            [lo, hi],
            [coulomb_lo, coulomb_hi],
            root_wins,
            coeffs,
            Float64[thr < lo ? 1.0 : 0.0 for thr in thresholds],
            thresholds,
            ellipse,
            mid .+ half .* nodes,
            cheb_mat,
            fold_weights,
            energies,
            sigma,
            theta_u,
            width_u,
            angle_index,
            node_weight,
            circle_nodes,
            trues(length(spec.sectors)),
            any(>(0.0), width),
            nothing,
            nothing,
            nothing,
            UnitRange{Int}[],
            unique_eps,
            exit_slices,
        )
    end

    pw, all_splits = _build_piecewise_coulomb(
        spec, thresholds, coulomb_lo, coulomb_hi, n_ell, options.coulomb_tolerance
    )
    ellipse = _bound_ellipse_to_coulomb(pw, thresholds, lo, hi, ellipse)
    panels, split_energies = _build_panel_layout(lo, hi, all_splits)

    node_list = Vector{Float64}[]
    weight_list = Matrix{Float64}[]
    cheb_blocks = Matrix{Float64}[]
    panel_slices = UnitRange{Int}[]
    offset = 0
    for (k, (p_lo, p_hi, root_side)) in enumerate(panels)
        deg_k = _panel_degree(
            p_lo, p_hi, lo, hi, ellipse, win.external_thresholds, options; is_root = (root_side !== nothing)
        )
        ne, cm, wm = _panel_fold_weights(
            p_lo,
            p_hi,
            deg_k,
            energies,
            sigma;
            root_side = root_side,
            include_right_edge = (k == length(panels)),
        )
        push!(node_list, ne)
        push!(cheb_blocks, cm)
        push!(weight_list, wm)
        push!(panel_slices, (offset + 1):(offset + length(ne)))
        offset += length(ne)
    end

    total_nodes = offset
    block_cheb = zeros(Float64, total_nodes, total_nodes)
    for (sl, blk) in zip(panel_slices, cheb_blocks)
        block_cheb[sl, sl] = blk
    end

    return AnalyticFold(
        [lo, hi],
        [coulomb_lo, coulomb_hi],
        zeros(Float64, 2, n_pair),
        zeros(Float64, 1, 4, n_ell, n_pair),
        Float64[thr < lo ? 1.0 : 0.0 for thr in thresholds],
        thresholds,
        ellipse,
        reduce(vcat, node_list),
        block_cheb,
        reduce(hcat, weight_list),
        energies,
        sigma,
        theta_u,
        width_u,
        angle_index,
        node_weight,
        circle_nodes,
        trues(length(spec.sectors)),
        any(>(0.0), width),
        nothing,
        pw,
        split_energies,
        panel_slices,
        unique_eps,
        exit_slices,
    )
end

function _coulomb_l_minus_b(
        spec::ProblemSpec, fold::AnalyticFold, sector::Int, energies::AbstractVector{ComplexF64}
    )
    info = spec.sectors[sector]
    n_ch = length(info.ells)
    n_e = length(energies)
    out = Matrix{ComplexF64}(undef, n_ch, n_e)

    if fold.piecewise_coulomb === nothing
        for (c_idx, (pair, ell, boundary)) in enumerate(
                zip(info.pair_indices, info.ells, info.boundary_conditions)
            )
            sign_v = fold.open_pairs[pair] > 0.0 ? 1.0 : -1.0
            lo, hi = fold.coulomb_root_windows[1, pair], fold.coulomb_root_windows[2, pair]
            thr = fold.thresholds_mev[pair]
            c_logp = view(fold.coulomb_coefficients, :, 1, ell + 1, pair)
            c_s = view(fold.coulomb_coefficients, :, 2, ell + 1, pair)
            for (ei, z) in enumerate(energies)
                u = (2.0 * sqrt(sign_v * (z - thr)) - lo - hi) / (hi - lo)
                log_p = _chebval_scalar(u, c_logp)
                shift = _chebval_scalar(u, c_s)
                out[c_idx, ei] = shift - boundary + im * fold.open_pairs[pair] * exp(log_p)
            end
        end
        return out
    end

    pw = fold.piecewise_coulomb
    for (c_idx, (pair, ell, boundary)) in enumerate(
            zip(info.pair_indices, info.ells, info.boundary_conditions)
        )
        thr = fold.thresholds_mev[pair]
        if pw.pair_is_neutral[pair]
            for (ei, z) in enumerate(energies)
                out[c_idx, ei] = neutral_coulomb_l(
                    pw.pair_reduced_mass_mev[pair],
                    pw.pair_channel_radius_fm[pair],
                    thr,
                    ell,
                    z,
                ) - boundary
            end
            continue
        end
        for (ei, z) in enumerate(energies)
            j = count(s -> real(z) >= s, view(pw.splits_cm, pair, :)) + 1
            lo, hi = pw.piece_windows[1, j, pair], pw.piece_windows[2, j, pair]
            is_open = pw.piece_is_open[j, pair]
            is_lin = pw.piece_is_linear[j, pair]
            x = if is_lin > 0.0
                (2.0 * z - lo - hi) / (hi - lo)
            else
                sign_v = is_open > 0.0 ? 1.0 : -1.0
                (2.0 * sqrt(sign_v * (z - thr)) - lo - hi) / (hi - lo)
            end
            log_p = _chebval_scalar(x, view(pw.piece_coefficients, :, 1, ell + 1, j, pair))
            shift = _chebval_scalar(x, view(pw.piece_coefficients, :, 2, ell + 1, j, pair))
            if is_open > 0.0 && is_lin == 0.0
                u_val = sqrt(z - thr)
                out[c_idx, ei] = shift - boundary + im * exp(log_p - pw.pair_gamow_scale[pair] / u_val)
            else
                out[c_idx, ei] = shift - boundary
            end
        end
    end
    return out
end

"""
    prune_fixed_levels(spec::ProblemSpec, fold::AnalyticFold, params::Params, free::Params) -> AnalyticFold

Skip pole searches and circles for fixed levels that stay strictly diagonally
dominant across the Bernstein ellipse.
"""
function prune_fixed_levels(
        spec::ProblemSpec, fold::AnalyticFold, params::Params, free::Params
    )
    lo, hi = fold.window_mev[1], fold.window_mev[2]
    rho = fold.pole_ellipse
    boundary = ComplexF64[
        let ang = 2.0 * pi * j / 256
            x = 0.5 * (rho * cis(ang) + cis(-ang) / rho)
            0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        end
            for j in 0:255
    ]

    searched = Bool[]
    n_circles = 0
    s0 = spec.pairs[1].separation_energy_mev

    for (i, (sec_spec, sec_p, sec_mask)) in enumerate(
            zip(spec.sectors, params.sectors, free.sectors)
        )
        energies = sec_p.energies_mev .- s0
        if isempty(energies)
            push!(searched, false)
            continue
        end
        gammas = sec_p.gammas
        n_lvl = length(energies)
        floats = [Bool(sec_mask.energies_mev[k] != 0.0) || any(!=(0.0), view(sec_mask.gammas, :, k)) for k in 1:n_lvl]
        bg_floats = any(!=(0.0), sec_mask.r0_triu) || any(!=(0.0), sec_mask.r1_diag)
        l_val = _coulomb_l_minus_b(spec, fold, i, boundary)

        n_bnd = length(boundary)
        coupling = Array{Float64, 3}(undef, n_lvl, n_lvl, n_bnd)
        if !sec_spec.has_background
            for e in 1:n_bnd
                lv = view(l_val, :, e)
                c_mat = abs.(transpose(gammas) * (lv .* gammas))
                coupling[:, :, e] = c_mat
            end
        else
            n_ch = length(sec_spec.ells)
            r0_full = zeros(Float64, n_ch, n_ch)
            rows, cols = triu_indices(n_ch)
            for (k, (r, c)) in enumerate(zip(rows, cols))
                r0_full[r, c] = sec_p.r0_triu[k]
                r0_full[c, r] = sec_p.r0_triu[k]
            end
            r1_diag = sec_spec.has_background_slope ? sec_p.r1_diag : nothing
            eye_c = Matrix{ComplexF64}(I, n_ch, n_ch)
            for (e, z) in enumerate(boundary)
                lv = view(l_val, :, e)
                r_bg = ComplexF64.(r0_full)
                if r1_diag !== nothing
                    r_bg .+= (z + s0 - sec_spec.background_reference_mev) .* Diagonal(ComplexF64.(r1_diag))
                end
                m = eye_c .- r_bg .* transpose(lv)
                dressed = m \ ComplexF64.(gammas)
                coupling[:, :, e] = abs.(transpose(gammas) * (lv .* dressed))
            end
        end

        row = Float64[maximum(sum(coupling[r_i, :, e]) for e in 1:n_bnd) for r_i in 1:n_lvl]
        outside = [bernstein_parameter((2.0 * e - lo - hi) / (hi - lo)) > rho for e in energies]
        distance = Float64[
            outside[k] ? minimum(abs(energies[k] - zb) for zb in boundary) : 0.0
                for k in 1:n_lvl
        ]
        sector_is_fixed = !any(floats) && !bg_floats
        if sector_is_fixed && all(distance .> row)
            push!(searched, false)
            continue
        end
        push!(searched, true)
        far = [!floats[k] && !bg_floats && distance[k] > 2.0 * row[k] && !sector_is_fixed for k in 1:n_lvl]
        n_circles += count(!, far)
    end

    return AnalyticFold(
        fold.window_mev,
        fold.coulomb_window_mev,
        fold.coulomb_root_windows,
        fold.coulomb_coefficients,
        fold.open_pairs,
        fold.thresholds_mev,
        fold.pole_ellipse,
        fold.node_energies_mev,
        fold.chebyshev_matrix,
        fold.fold_weights,
        fold.energies_mev,
        fold.sigma_mev,
        fold.theta_deg,
        fold.half_width_deg,
        fold.angle_index,
        fold.node_weight,
        fold.circle_nodes,
        searched,
        fold.windowed,
        n_circles,
        fold.piecewise_coulomb,
        fold.panel_split_energies,
        fold.panel_slices,
        fold.exit_pairs,
        fold.exit_angle_slices,
    )
end

"""
    merge_energy_range(spec::ProblemSpec, first, second; options=AnalyticFoldOptions()) -> Bool

Return `true` when two `(energies, sigma)` datasets share one overlapping fold
window within 16 extra remainder nodes.
"""
function merge_energy_range(
        spec::ProblemSpec,
        first::Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}},
        second::Tuple{AbstractVector{<:Real}, AbstractVector{<:Real}};
        options::AnalyticFoldOptions = AnalyticFoldOptions(),
    )
    e1, s1 = Float64.(collect(first[1])), Float64.(collect(first[2]))
    e2, s2 = Float64.(collect(second[1])), Float64.(collect(second[2]))
    if max(minimum(e1), minimum(e2)) > min(maximum(e1), maximum(e2))
        return false
    end
    try
        alone = max(
            _fold_window(spec, e1, s1, options).total_nodes,
            _fold_window(spec, e2, s2, options).total_nodes,
        )
        joint = _fold_window(spec, vcat(e1, e2), vcat(s1, s2), options).total_nodes
        return joint <= alone + 16
    catch err
        err isa ArgumentError && return false
        rethrow()
    end
end
