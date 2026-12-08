# Differentiable R-matrix forward pass for bare, acceptance-averaged, and quadrature-folded cross sections.

function _unit_scale(unit::Symbol)
    unit === :barn && return FM2_TO_BARN
    unit === :millibarn && return FM2_TO_MILLIBARN
    unit === :fm2 && return 1.0
    throw(ArgumentError("unknown unit $(repr(unit)); expected :barn, :millibarn, or :fm2"))
end

function _legendre_table(max_ell::Int, x::T) where {T <: Number}
    FT = float(T)
    xf = FT(x)
    table = Vector{FT}(undef, max_ell + 1)
    @inbounds table[1] = one(FT)
    if max_ell >= 1
        @inbounds table[2] = xf
        for n in 1:(max_ell - 1)
            @inbounds table[n + 2] = ((2 * n + 1) * xf * table[n + 1] - n * table[n]) / (n + 1)
        end
    end
    return table
end

function _legendre_table(max_ell::Int, xs::AbstractVector{T}) where {T <: Number}
    FT = float(T)
    m = length(xs)
    table = Matrix{FT}(undef, max_ell + 1, m)
    @inbounds for j in 1:m
        table[1, j] = one(FT)
    end
    if max_ell >= 1
        @inbounds for j in 1:m
            table[2, j] = FT(xs[j])
        end
        for n in 1:(max_ell - 1)
            @inbounds for j in 1:m
                table[n + 2, j] = ((2 * n + 1) * FT(xs[j]) * table[n + 1, j] - n * table[n, j]) / (n + 1)
            end
        end
    end
    return table
end

struct _EnergyState{CT <: Number, RT <: Number}
    t_vals::Vector{CT}
    k_in::RT
    eta_in::RT
end

function _build_brune_states(spec::ProblemSpec, params::Params{T}) where {T <: Number}
    return Union{Nothing, BruneSectorState}[
        sector.observed ? brune_sector_state(spec, sector_spec, sector) : nothing
            for (sector_spec, sector) in zip(spec.sectors, params.sectors)
    ]
end

function _forward_energy_state(
        spec::ProblemSpec,
        params::Params{T},
        brune_states::AbstractVector,
        e_cm::TE,
    ) where {T <: Number, TE <: Real}
    RT = float(promote_type(T, TE))
    CT = complex(RT)
    n_pair = length(spec.pairs)

    e_x = RT(e_cm) + RT(spec.pairs[1].separation_energy_mev)
    k_by_pair = Vector{RT}(undef, n_pair)
    η_by_pair = Vector{RT}(undef, n_pair)
    p_by_pair = Vector{Vector{RT}}(undef, n_pair)
    s_by_pair = Vector{Vector{RT}}(undef, n_pair)
    c_by_pair = Vector{Vector{RT}}(undef, n_pair)
    sp_by_pair = Vector{Vector{RT}}(undef, n_pair)

    for (p_idx, (pair_spec, expansion)) in enumerate(zip(spec.pairs, spec.coulomb_expansions))
        μ = pair_spec.reduced_mass_mev
        e_cm_pair = e_x - RT(pair_spec.separation_energy_mev)
        ep_val = _primal_float(e_cm_pair)
        is_open = ep_val > 0.0
        mag_safe = ep_val > 0.0 ? e_cm_pair : (ep_val < 0.0 ? -e_cm_pair : one(RT))
        k = sqrt(2.0 * μ * mag_safe) / HBAR_C_MEV_FM
        η = pair_spec.charge_product == 0 ? zero(RT) :
            (FINE_STRUCTURE_CONSTANT * pair_spec.charge_product * μ / (HBAR_C_MEV_FM * k))
        k_by_pair[p_idx] = is_open ? k : RT(sqrt(2.0 * μ * 1.0) / HBAR_C_MEV_FM)
        η_by_pair[p_idx] = η

        pv, sv, cv, spv = evaluate_coulomb_expansion(expansion, e_cm_pair)
        p_by_pair[p_idx] = RT.(pv)
        s_by_pair[p_idx] = RT.(sv)
        c_by_pair[p_idx] = RT.(cv)
        sp_by_pair[p_idx] = RT.(spv)
    end

    u_flat = CT[]
    for (s_idx, (sector_spec, sector_params)) in enumerate(zip(spec.sectors, params.sectors))
        n_ch = length(sector_spec.ells)
        p_c = Vector{RT}(undef, n_ch)
        s_c = Vector{RT}(undef, n_ch)
        c_c = Vector{RT}(undef, n_ch)
        sp_c = Vector{RT}(undef, n_ch)
        @inbounds for c in 1:n_ch
            pi = sector_spec.pair_indices[c]
            l_idx = sector_spec.ells[c] + 1
            p_c[c] = p_by_pair[pi][l_idx]
            s_c[c] = s_by_pair[pi][l_idx]
            c_c[c] = c_by_pair[pi][l_idx]
            sp_c[c] = sp_by_pair[pi][l_idx]
        end
        u = _sector_collision_real(sector_spec, sector_params, brune_states[s_idx], p_c, s_c, c_c, sp_c, e_x)
        # Flatten row-major (ch_in outer, ch_out inner) matching _build_transitions.
        @inbounds for i in 1:n_ch, j in 1:n_ch
            push!(u_flat, CT(u[i, j]))
        end
    end

    n_tr = length(spec.transitions)
    t_vals = Vector{CT}(undef, n_tr)
    @inbounds for (k, tr) in enumerate(spec.transitions)
        δ = tr.is_elastic ? one(CT) : zero(CT)
        om_in = coulomb_relative_phase(η_by_pair[tr.pair_index_in], tr.ell_in)
        om_out = coulomb_relative_phase(η_by_pair[tr.pair_index_out], tr.ell_out)
        t_vals[k] = exp(im * (om_in + om_out)) * (δ - u_flat[k])
    end

    return _EnergyState{CT, RT}(t_vals, k_by_pair[1], η_by_pair[1])
end

# Collision matrix of one sector at the real excitation energy `e_x`, from the channel
# penetrabilities, shifts and hard-sphere phases (cos, sin).
function _sector_collision_real(
        sector_spec::SectorSpec,
        sector_params::SectorParams,
        brune_state::Union{Nothing, BruneSectorState},
        p_c::AbstractVector,
        s_c::AbstractVector,
        c_c::AbstractVector,
        sp_c::AbstractVector,
        e_x::Number,
    )
    r_bg, _ = sector_background(sector_spec, sector_params, e_x)
    if sector_params.observed
        return collision_matrix_observed(
            brune_state::BruneSectorState,
            p_c,
            s_c,
            sector_spec.boundary_conditions,
            e_x;
            cos_phi = c_c,
            sin_phi = sp_c,
            r_bg = r_bg,
        )
    end
    return collision_matrix(
        sector_params.energies_mev,
        sector_params.gammas,
        p_c,
        s_c,
        sector_spec.boundary_conditions,
        e_x;
        cos_phi = c_c,
        sin_phi = sp_c,
        r_bg = r_bg,
    )
end

struct _AngularTables
    nuclear::Matrix{Float64}
    interference::Vector{Float64}
    sin_half::Float64
end

struct _WindowTables
    nuclear::Matrix{Float64}
    log_s_low::Float64
    log_ratio::Float64
end

function _nuclear_transitions(spec::ProblemSpec, exit_pair_index::Int)
    return Int[
        i for (i, tr) in enumerate(spec.transitions)
            if tr.pair_index_in == 1 && tr.pair_index_out == exit_pair_index
    ]
end

function _nuclear_matrix(
        spec::ProblemSpec, legendre_table::AbstractVector{Float64}, exit_pair_index::Int
    )
    index = _nuclear_transitions(spec, exit_pair_index)
    n_idx = length(index)
    pos = Dict{Int, Int}(t_idx => k for (k, t_idx) in enumerate(index))
    mat = zeros(Float64, n_idx, n_idx)
    @inbounds for c in spec.route_b_coefficients
        if c.pair_index_out == exit_pair_index
            mat[pos[c.transition_index_1], pos[c.transition_index_2]] +=
                c.coefficient * legendre_table[c.l_rank + 1]
        end
    end
    target_mult = Float64(spec.pairs[1].twice_spin_target + 1)
    scale = inv(2.0 * pi * target_mult)
    mat .*= scale
    return 0.5 .* (mat .+ transpose(mat))
end

function _angular_tables(spec::ProblemSpec, theta_deg::Float64, exit_pair_index::Int)
    theta_rad = deg2rad(theta_deg)
    leg = _legendre_table(spec.max_l_rank, cos(theta_rad))
    inv_sqrt_pi = inv(sqrt(pi))
    interference = Float64[
        (tr.is_elastic && tr.pair_index_in == 1) ? tr.stat_weight * leg[tr.ell_in + 1] * inv_sqrt_pi : 0.0
            for tr in spec.transitions
    ]
    return _AngularTables(
        _nuclear_matrix(spec, leg, exit_pair_index),
        interference,
        sin(0.5 * theta_rad),
    )
end

function _window_tables(
        spec::ProblemSpec, theta_deg::Float64, half_width_deg::Float64, exit_pair_index::Int
    )
    θ = deg2rad(theta_deg)
    hw = deg2rad(half_width_deg)
    nodes, weights = gauss_legendre(fld(spec.max_l_rank, 2) + 1)
    cos_t = cos(θ) * cos(hw)
    sin_t = sin(θ) * sin(hw)
    xs = Float64[cos_t + sin_t * u for u in nodes]
    mean_leg = vec(_legendre_table(spec.max_l_rank, xs) * (weights ./ 2.0))
    lower = 0.5 * (θ - hw)
    return _WindowTables(
        _nuclear_matrix(spec, mean_leg, exit_pair_index),
        2.0 * log(sin(lower)),
        2.0 * log1p(2.0 * cos(0.5 * θ) * sin(0.5 * hw) / sin(lower)),
    )
end

function _shifted_legendre_coefficients(ell::Int)
    return Float64[
        (iseven(k) ? 1.0 : -1.0) * Float64(binomial(ell, k)) * Float64(binomial(ell + k, k))
            for k in 0:ell
    ]
end

function _interference_power_coefficients(spec::ProblemSpec)
    n_tr = length(spec.transitions)
    max_power = 0
    for tr in spec.transitions
        if tr.is_elastic && tr.pair_index_in == 1 && tr.ell_in > max_power
            max_power = tr.ell_in
        end
    end
    table = zeros(Float64, n_tr, max_power + 1)
    inv_sqrt_pi = inv(sqrt(pi))
    for (i, tr) in enumerate(spec.transitions)
        if tr.is_elastic && tr.pair_index_in == 1
            row = tr.stat_weight .* _shifted_legendre_coefficients(tr.ell_in) .* inv_sqrt_pi
            table[i, 1:(tr.ell_in + 1)] = row
        end
    end
    return table
end

function _expm1(z::Number)
    return abs(_primal_float(z)) < 1.0e-5 ? z * (1.0 + z * (0.5 + z / 6.0)) : exp(z) - 1.0
end

function _window_moments(tables::_WindowTables, exponents::AbstractVector{CE}) where {CE <: Number}
    u = tables.log_ratio
    if u == 0.0
        return Complex{real(float(CE))}[exp((a - 1.0) * tables.log_s_low) for a in exponents]
    end
    den_u = expm1(u)
    return Complex{real(float(CE))}[
        exp((a - 1.0) * tables.log_s_low) * (_expm1(a * u) / (a * den_u))
            for a in exponents
    ]
end

function _cross_section_form(
        spec::ProblemSpec,
        tables::Union{_AngularTables, _WindowTables},
        t_vals::AbstractVector{CT},
        t_tilde::AbstractVector{CT},
        k_in::RK,
        η_in::RK,
        exit_pair_index::Int = 1;
        nuc_idx::AbstractVector{Int} = _nuclear_transitions(spec, exit_pair_index),
        inter_coeffs::Union{Nothing, Matrix{Float64}} = nothing,
    ) where {CT <: Number, RK <: Number}
    geom_factor = pi / (k_in * k_in)
    n_nuc = length(nuc_idx)
    nuc_mat = tables.nuclear

    # Bilinear form sum_{a,b} t_vals[idx[a]] * nuc[a, b] * t_tilde[idx[b]] without conjugating transpose.
    total = zero(CT)
    @inbounds for b in 1:n_nuc
        tt_b = t_tilde[nuc_idx[b]]
        col_sum = zero(CT)
        for a in 1:n_nuc
            col_sum += t_vals[nuc_idx[a]] * nuc_mat[a, b]
        end
        total += col_sum * tt_b
    end

    if exit_pair_index == 1 && spec.pairs[1].charge_product != 0
        if tables isa _WindowTables
            amplitude = η_in / sqrt(4.0 * pi)
            rutherford = amplitude * amplitude * exp(-2.0 * tables.log_s_low - tables.log_ratio)
            coeffs = inter_coeffs === nothing ? _interference_power_coefficients(spec) : inter_coeffs
            n_tr, n_pw = size(coeffs)
            powers = Float64[Float64(k - 1) for k in 1:n_pw]
            moms_fc = _window_moments(tables, [CT(p) - im * η_in for p in powers])
            moms_ft = _window_moments(tables, [CT(p) + im * η_in for p in powers])

            acc_fc = zero(CT)
            acc_ft = zero(CT)
            @inbounds for i in 1:n_tr
                w_fc = zero(CT)
                w_ft = zero(CT)
                for p in 1:n_pw
                    c = coeffs[i, p]
                    c == 0.0 && continue
                    w_fc += c * moms_fc[p]
                    w_ft += c * moms_ft[p]
                end
                acc_fc += w_fc * t_tilde[i]
                acc_ft += w_ft * t_vals[i]
            end
            interference = amplitude * (acc_fc - acc_ft) / (2im)
            total = total + rutherford - interference
        else
            sin_h = tables.sin_half
            amp_mag = η_in / (sqrt(4.0 * pi) * sin_h * sin_h)
            phase_arg = 2.0 * η_in * log(sin_h)
            fc = amp_mag * exp(-im * phase_arg)
            fc_tilde = amp_mag * exp(im * phase_arg)

            dot_tilde = zero(CT)
            dot_vals = zero(CT)
            inter = tables.interference
            @inbounds for i in eachindex(inter)
                w = inter[i]
                w == 0.0 && continue
                dot_tilde += w * t_tilde[i]
                dot_vals += w * t_vals[i]
            end
            interference = (dot_tilde * fc - dot_vals * fc_tilde) / (2im)
            total = total + amp_mag * amp_mag - interference
        end
    end
    return geom_factor * total
end

# Transitions that can carry Coulomb-nuclear interference: elastic, entrance pair.
_interference_transitions(spec::ProblemSpec) =
    Int[i for (i, tr) in enumerate(spec.transitions) if tr.is_elastic && tr.pair_index_in == 1]

"""
    _form_terms(spec, tables, k_in, η_in, exit_pair_index, inter_idx, inter_coeffs) -> (geom, r, u, v)

Return the coefficients of `_cross_section_form` as a bilinear form in the transition
values `t` and their analytic conjugates `t̃`:

    form = geom * (t[nuc]ᵀ N t̃[nuc] + r - (u ⋅ t̃[inter_idx] - v ⋅ t[inter_idx]) / 2i)

with `N = tables.nuclear`. `u` and `v` hold one value for each entry of `inter_idx`.
"""
function _form_terms(
        spec::ProblemSpec,
        tables::Union{_AngularTables, _WindowTables},
        k_in::Number,
        η_in::Number,
        exit_pair_index::Int,
        inter_idx::AbstractVector{Int},
        inter_coeffs::Matrix{Float64},
    )
    CT = complex(float(promote_type(typeof(k_in), typeof(η_in))))
    geom = CT(pi / (k_in * k_in))
    n_inter = length(inter_idx)
    u = zeros(CT, n_inter)
    v = zeros(CT, n_inter)
    r = zero(CT)
    if exit_pair_index == 1 && spec.pairs[1].charge_product != 0
        if tables isa _WindowTables
            amplitude = η_in / sqrt(4.0 * pi)
            r = CT(amplitude * amplitude * exp(-2.0 * tables.log_s_low - tables.log_ratio))
            n_pw = size(inter_coeffs, 2)
            powers = Float64[Float64(k - 1) for k in 1:n_pw]
            moms_fc = _window_moments(tables, [CT(pw) - im * η_in for pw in powers])
            moms_ft = _window_moments(tables, [CT(pw) + im * η_in for pw in powers])
            @inbounds for (k, i) in enumerate(inter_idx)
                w_fc = zero(CT)
                w_ft = zero(CT)
                for pw in 1:n_pw
                    c = inter_coeffs[i, pw]
                    c == 0.0 && continue
                    w_fc += c * moms_fc[pw]
                    w_ft += c * moms_ft[pw]
                end
                u[k] = amplitude * w_fc
                v[k] = amplitude * w_ft
            end
        else
            sin_h = tables.sin_half
            amp_mag = η_in / (sqrt(4.0 * pi) * sin_h * sin_h)
            phase_arg = 2.0 * η_in * log(sin_h)
            fc = amp_mag * exp(-im * phase_arg)
            fc_tilde = amp_mag * exp(im * phase_arg)
            r = CT(amp_mag * amp_mag)
            @inbounds for (k, i) in enumerate(inter_idx)
                u[k] = fc * tables.interference[i]
                v[k] = fc_tilde * tables.interference[i]
            end
        end
    end
    return geom, r, u, v
end

function _forward_point_table(
        spec::ProblemSpec,
        state::_EnergyState{CT, RT},
        tbl::_AngularTables,
        exit_pair_index::Int,
        nuc_idx::Vector{Int},
    ) where {CT, RT}
    t_conj = conj.(state.t_vals)
    return real(
        _cross_section_form(
            spec, tbl, state.t_vals, t_conj, state.k_in, state.eta_in, exit_pair_index; nuc_idx = nuc_idx
        )
    )
end

function _forward_window_table(
        spec::ProblemSpec,
        state::_EnergyState{CT, RT},
        tbl::_WindowTables,
        exit_pair_index::Int,
        nuc_idx::Vector{Int},
        inter_coeffs::Matrix{Float64},
    ) where {CT, RT}
    t_conj = conj.(state.t_vals)
    return real(
        _cross_section_form(
            spec,
            tbl,
            state.t_vals,
            t_conj,
            state.k_in,
            state.eta_in,
            exit_pair_index;
            nuc_idx = nuc_idx,
            inter_coeffs = inter_coeffs,
        )
    )
end

"""Static container batching multiple unfolded datasets across one shared T-matrix pass."""
struct UnfoldedBatch
    unique_energies_mev::Vector{Float64}
    energy_index::Vector{Int}
    exit_pair_slices::Vector{Tuple{Int, UnitRange{Int}}}
end

"""
    UnfoldedBatch(energies_mev, exit_pairs)

Build a batch from the energy and the exit pair of each point. The energies are
deduplicated. Consecutive points with the same exit pair form one slice.
"""
function UnfoldedBatch(energies_mev::AbstractVector{<:Real}, exit_pairs::AbstractVector{<:Integer})
    length(energies_mev) == length(exit_pairs) ||
        throw(DimensionMismatch("energies_mev and exit_pairs must have the same length"))
    e = Float64.(energies_mev)
    unique_e = sort!(unique(e))
    position = Dict(v => i for (i, v) in enumerate(unique_e))
    slices = Tuple{Int, UnitRange{Int}}[]
    for (i, ep) in enumerate(exit_pairs)
        if !isempty(slices) && slices[end][1] == ep
            slices[end] = (Int(ep), first(slices[end][2]):i)
        else
            push!(slices, (Int(ep), i:i))
        end
    end
    return UnfoldedBatch(unique_e, Int[position[v] for v in e], slices)
end

"""
    forward_unfolded_batch(spec, params, batch::UnfoldedBatch, theta_deg; acceptance=nothing, unit=:barn)

Evaluate multiple unfolded datasets from one shared T-matrix evaluation per unique energy.
"""
function forward_unfolded_batch(
        spec::ProblemSpec,
        params::Params{T},
        batch::UnfoldedBatch,
        theta_deg::AbstractVector{<:Real};
        acceptance::Union{Nothing, AngularAcceptance} = nothing,
        unit::Symbol = :barn,
    ) where {T <: Number}
    scale = _unit_scale(unit)
    RT = float(T)
    brune_states = _build_brune_states(spec, params)
    states = [_forward_energy_state(spec, params, brune_states, e) for e in batch.unique_energies_mev]

    n_total = length(batch.energy_index)
    length(theta_deg) == n_total || throw(DimensionMismatch("theta_deg length must match batch.energy_index"))
    half_width = acceptance === nothing ? nothing :
        (length(acceptance.half_width_deg) == 1 ? fill(acceptance.half_width_deg[1], n_total) : acceptance.half_width_deg)
    inter_coeffs = _interference_power_coefficients(spec)

    out = Vector{RT}(undef, n_total)
    for (ep, sl) in batch.exit_pair_slices
        nuc_idx = _nuclear_transitions(spec, ep)
        if half_width === nothing
            for idx in sl
                tbl = _angular_tables(spec, Float64(theta_deg[idx]), ep)
                st = states[batch.energy_index[idx]]
                out[idx] = _forward_point_table(spec, st, tbl, ep, nuc_idx) * scale
            end
        else
            for idx in sl
                tbl = _window_tables(spec, Float64(theta_deg[idx]), Float64(half_width[idx]), ep)
                st = states[batch.energy_index[idx]]
                out[idx] = _forward_window_table(spec, st, tbl, ep, nuc_idx, inter_coeffs) * scale
            end
        end
    end
    return out
end

function _broadcast_fold_inputs(energies_in, θ_in, half_width_in)
    to_arr(x) = x isa Real ? fill(x) : x
    e_a = to_arr(energies_in)
    t_a = to_arr(θ_in)
    h_a = half_width_in === nothing ? fill(0.0) : (
            length(half_width_in) == 1 && !(energies_in isa AbstractArray || θ_in isa AbstractArray) ?
            fill(half_width_in[1]) :
            (length(half_width_in) == 1 ? fill(half_width_in[1]) : half_width_in)
        )
    return _as_array(broadcast((e, t, h) -> (e, Float64(t), Float64(h)), e_a, t_a, h_a))
end

# Broadcast over only 0-d arrays returns a bare value. Wrap it so that callers can use ndims and [].
_as_array(x::AbstractArray) = x
_as_array(x) = fill(x)

"""
    forward(spec::ProblemSpec, params::Params, energies_mev, theta_deg; exit_pair_index=1, unit=:barn, acceptance=nothing, convolution=nothing, kernel=nothing)

Compute differential cross section `dsigma/dOmega` at `(energies_mev, theta_deg)`.
"""
function forward(
        spec::ProblemSpec,
        params::Params{T},
        energies_mev,
        theta_deg;
        exit_pair_index::Integer = 1,
        unit::Symbol = :barn,
        acceptance::Union{Nothing, AngularAcceptance} = nothing,
        convolution::Union{Nothing, EnergyConvolution} = nothing,
        kernel::Union{Nothing, ResolutionKernel2D} = nothing,
    ) where {T <: Number}
    if convolution !== nothing && kernel !== nothing
        throw(ArgumentError("convolution and kernel are mutually exclusive"))
    end
    ep = Int(exit_pair_index)
    (1 <= ep <= length(spec.pairs)) || throw(ArgumentError("exit_pair_index $(ep) out of range 1:$(length(spec.pairs))"))
    scale = _unit_scale(unit)
    nuc_idx = _nuclear_transitions(spec, ep)
    inter_coeffs = _interference_power_coefficients(spec)
    brune_states = _build_brune_states(spec, params)

    hw_vec = acceptance === nothing ? nothing : acceptance.half_width_deg
    bcast = _broadcast_fold_inputs(energies_mev, theta_deg, hw_vec)
    is_scalar = ndims(bcast) == 0 && (energies_mev isa Real) && (theta_deg isa Real)

    # Pre-extract quadrature offsets/weights cleanly
    function eval_point(e_val, th_val, hw_val, weight_val)
        st = _forward_energy_state(spec, params, brune_states, e_val)
        val = if acceptance === nothing
            tbl = _angular_tables(spec, th_val, ep)
            _forward_point_table(spec, st, tbl, ep, nuc_idx)
        else
            tbl = _window_tables(spec, th_val, hw_val, ep)
            _forward_window_table(spec, st, tbl, ep, nuc_idx, inter_coeffs)
        end
        return val * weight_val
    end

    if kernel !== nothing
        k_de = kernel.delta_energy_mev
        k_dt = kernel.delta_theta_deg
        k_w = kernel.weight
        per_point_rows = ndims(k_de) == 2
        if is_scalar && !per_point_rows
            e0, th0, hw0 = bcast[]
            acc = zero(float(promote_type(T, typeof(e0))))
            for j in eachindex(k_w)
                acc += eval_point(e0 + k_de[j], th0 + k_dt[j], hw0, k_w[j])
            end
            return acc * scale
        end
        res = map(CartesianIndices(bcast)) do cidx
            e0, th0, hw0 = bcast[cidx]
            de_row = per_point_rows ? view(k_de, cidx[1], :) : k_de
            dt_row = per_point_rows ? view(k_dt, cidx[1], :) : k_dt
            w_row = per_point_rows ? view(k_w, cidx[1], :) : k_w
            acc = zero(float(promote_type(T, typeof(e0))))
            for j in eachindex(w_row)
                acc += eval_point(e0 + de_row[j], th0 + dt_row[j], hw0, w_row[j])
            end
            acc * scale
        end
        return res
    elseif convolution !== nothing
        c_de = convolution.delta_energy_mev
        c_w = convolution.weight
        per_point_rows = ndims(c_de) == 2
        if is_scalar && !per_point_rows
            e0, th0, hw0 = bcast[]
            acc = zero(float(promote_type(T, typeof(e0))))
            for j in eachindex(c_w)
                acc += eval_point(e0 + c_de[j], th0, hw0, c_w[j])
            end
            return acc * scale
        end
        res = map(CartesianIndices(bcast)) do cidx
            e0, th0, hw0 = bcast[cidx]
            de_row = per_point_rows ? view(c_de, cidx[1], :) : c_de
            w_row = per_point_rows ? view(c_w, cidx[1], :) : c_w
            acc = zero(float(promote_type(T, typeof(e0))))
            for j in eachindex(w_row)
                acc += eval_point(e0 + de_row[j], th0, hw0, w_row[j])
            end
            acc * scale
        end
        return res
    end

    if is_scalar
        e0, th0, hw0 = bcast[]
        return eval_point(e0, th0, hw0, 1.0) * scale
    end
    return map(bcast) do (e0, th0, hw0)
        eval_point(e0, th0, hw0, 1.0) * scale
    end
end

"""
    cross_section(rxn::Reaction, energies_mev, theta_deg; resolution=nothing, exit_pair=1, unit=:barn, energy_range_mev=nothing)

Compute differential cross section for `rxn` at `(energies_mev, theta_deg)`.
"""
function cross_section(
        rxn::Reaction,
        energies_mev,
        theta_deg;
        resolution::Union{Nothing, Resolution} = nothing,
        exit_pair::Integer = 1,
        unit::Symbol = :barn,
        energy_range_mev::Union{Nothing, Tuple{Real, Real}} = nothing,
    )
    ep = Int(exit_pair)
    e_raw = energies_mev isa Real ? [Float64(energies_mev)] : Float64.(collect(energies_mev))
    t_raw = theta_deg isa Real ? [Float64(theta_deg)] : Float64.(collect(theta_deg))
    bcast = _as_array(
        broadcast(
            (e, t) -> (e, t), energies_mev isa Real ? fill(Float64(energies_mev)) : Float64.(collect(energies_mev)),
            theta_deg isa Real ? fill(Float64(theta_deg)) : Float64.(collect(theta_deg))
        )
    )
    e_vec = vec(Float64[p[1] for p in bcast])
    t_vec = vec(Float64[p[2] for p in bcast])
    e_range = if energy_range_mev === nothing
        lo_d, hi_d = extrema(e_vec)
        pad = max(0.05 * max(hi_d - lo_d, 0.5), 0.1)
        sig_pad = resolution === nothing ? 0.0 : 8.0 * maximum(per_point(resolution, length(e_vec)).energy_sigma_mev)
        (max(min(lo_d - pad - sig_pad, 0.5 * lo_d), 1.0e-4), hi_d + pad + sig_pad)
    else
        (Float64(energy_range_mev[1]), Float64(energy_range_mev[2]))
    end
    spec, params = compile_reaction(rxn; energy_range_mev = e_range)
    if resolution !== nothing
        pp = per_point(resolution, length(e_vec))
        has_e = any(>(0.0), pp.energy_sigma_mev)
        has_a = any(>(0.0), pp.angle_sigma_deg)
        has_w = any(>(0.0), pp.angle_half_width_deg)
        if has_e || has_a
            fold = build_analytic_fold(
                spec,
                e_vec,
                t_vec,
                pp.energy_sigma_mev;
                half_width_deg = has_w ? pp.angle_half_width_deg : nothing,
                angle_sigma_deg = has_a ? pp.angle_sigma_deg : nothing,
                correlation = has_a ? pp.correlation : 0.0,
            )
            vals = forward_analytic_fold(spec, params, fold; exit_pair_index = ep, unit = unit)
            return ndims(bcast) == 0 ? vals[1] : reshape(vals, size(bcast))
        elseif has_w
            acc = angular_acceptance(pp.angle_half_width_deg)
            check_acceptance_window(t_vec, pp.angle_half_width_deg)
            vals = forward(spec, params, e_vec, t_vec; exit_pair_index = ep, unit = unit, acceptance = acc)
            return ndims(bcast) == 0 ? vals[1] : reshape(vals, size(bcast))
        end
    end
    vals = forward(spec, params, e_vec, t_vec; exit_pair_index = ep, unit = unit)
    return ndims(bcast) == 0 ? vals[1] : reshape(vals, size(bcast))
end
