# Compile a Reaction into the setup-time (ProblemSpec, Params) representation.

"""Step size in MeV for central finite differences of `dS_c/dE`."""
const SLOPE_STEP_MEV = 1.0e-4

"""Default energy half width in MeV for floating observed levels without explicit bounds."""
const OBSERVED_ENERGY_REACH_MEV = 5.0

# Energies in this file are measured from the channel's own threshold (`Ex - separation_energy`).
# Thus the pair spec has threshold 0 here. `ChannelPair.threshold_mev` is relative to the
# entrance pair and must not be subtracted again.
_channel_frame_spec(pair::ChannelPair) =
    ParticlePairSpec(to_spec(pair.projectile), to_spec(pair.target), 0.0)

function _open_channel_p_and_s(
        pair_spec::ParticlePairSpec, ecm::Float64, radius_fm::Float64, ell::Int
    )
    coords = open_channel_coordinates(pair_spec, [ecm], [radius_fm])
    rho = coords.rho[1, 1]
    eta = coords.eta[1]
    fc, gc, fcp, gcp = coulomb_functions(rho, eta, Float64(ell), 1)
    f, g, fp, gp = fc[1], gc[1], fcp[1], gcp[1]
    denom = f * f + g * g
    return rho / denom, rho * (f * fp + g * gp) / denom
end

function _closed_channel_s(
        pair_spec::ParticlePairSpec, ecm::Float64, radius_fm::Float64, ell::Int
    )
    coords = closed_channel_coordinates(pair_spec, [ecm], [radius_fm])
    return closed_channel_shift_function(coords.kappa_a[1, 1], coords.eta[1], ell)
end

"""
    channel_shift(rxn::Reaction, ch::ReactionChannel, energy_mev::Real) -> Float64

Shift function `S_c` of `ch` at excitation energy `energy_mev` (MeV).
"""
function channel_shift(rxn::Reaction, ch::ReactionChannel, energy_mev::Real)
    ecm = Float64(energy_mev) - effective_separation_energy(ch.pair, rxn)
    rad = effective_channel_radius(ch.pair, rxn)
    ps = _channel_frame_spec(ch.pair)
    if ecm > 0.0
        return _open_channel_p_and_s(ps, ecm, rad, ch.ell)[2]
    end
    return _closed_channel_s(ps, min(ecm, -1.0e-9), rad, ch.ell)
end

"""
    shift_and_slope(rxn::Reaction, ch::ReactionChannel, energy_mev::Real) -> (Float64, Float64)

Return `(S_c, dS_c/dE)` at `energy_mev` using central finite difference `SLOPE_STEP_MEV`.
"""
function shift_and_slope(rxn::Reaction, ch::ReactionChannel, energy_mev::Real)
    e = Float64(energy_mev)
    h = SLOPE_STEP_MEV
    slope = (channel_shift(rxn, ch, e + h) - channel_shift(rxn, ch, e - h)) / (2.0 * h)
    return channel_shift(rxn, ch, e), slope
end

function _penetrability(lvl::Level, ch::ReactionChannel, rxn::Reaction)
    ecm = lvl.energy_mev - effective_separation_energy(ch.pair, rxn)
    if ecm <= 0.0
        throw(
            ArgumentError(
                "Gamma width given for level at $(lvl.energy_mev) MeV, channel $(repr(ch.label)), which is at or below threshold; use an Amplitude"
            )
        )
    end
    return _open_channel_p_and_s(
        _channel_frame_spec(ch.pair), ecm, effective_channel_radius(ch.pair, rxn), ch.ell
    )[1]
end

function _derive_boundary_condition(rxn::Reaction, ch::ReactionChannel, sector::Sector)
    if rxn.boundary_conditions !== nothing
        key = (format_jpi(sector.jpi), ch.label)
        if haskey(rxn.boundary_conditions, key)
            return rxn.boundary_conditions[key]
        end
    end
    if isempty(sector.levels)
        bg = sector.background
        bg === nothing && throw(ArgumentError("sector $(format_jpi(sector.jpi)) has no levels or background"))
        return channel_shift(rxn, ch, bg.reference_energy_mev)
    end
    ps = _channel_frame_spec(ch.pair)
    sep = effective_separation_energy(ch.pair, rxn)
    rad = effective_channel_radius(ch.pair, rxn)
    ecm0 = sector.levels[1].energy_mev - sep
    if ecm0 > 0.0
        return _open_channel_p_and_s(ps, ecm0, rad, ch.ell)[2]
    elseif ecm0 < 0.0
        return _closed_channel_s(ps, ecm0, rad, ch.ell)
    end
    throw(
        ArgumentError(
            "cannot derive boundary condition for channel $(repr(ch.label)): first level of Jpi $(format_jpi(sector.jpi)) sits at threshold"
        )
    )
end

function _background_r1_slope_term(
        rxn::Reaction, lvl::Level, ch::ReactionChannel, shift::Float64
    )
    jpi = spin_parity(lvl)
    bg = nothing
    for b in rxn.backgrounds
        if spin_parity(b) == jpi
            bg = b
            break
        end
    end
    (bg === nothing || bg.r1 === nothing) && return 0.0
    bg_idx = findfirst(==(ch.label), bg.channels)
    bg_idx === nothing && return 0.0
    r1_c = bg.r1[bg_idx]
    r1_c == 0.0 && return 0.0
    sec = first(s for s in reaction_sectors(rxn) if s.jpi == jpi)
    b_c = _derive_boundary_condition(rxn, ch, sec)
    return r1_c * (shift - b_c)^2
end

"""
    observed_amplitudes(lvl::Level, rxn::Reaction) -> Dict{String, Float64}

Convert a level's observed widths or amplitudes into observed reduced-width amplitudes (MeV^(1/2)).
"""
function observed_amplitudes(lvl::Level, rxn::Reaction)
    amplitudes = Dict{String, Float64}()
    ratios = Dict{String, Float64}()
    numerator = 1.0
    denominator = 1.0
    for (lbl, width) in lvl.widths
        ch = find_channel(rxn, lbl)
        shift, slope = shift_and_slope(rxn, ch, lvl.energy_mev)
        slope += _background_r1_slope_term(rxn, lvl, ch, shift)
        if width isa Amplitude
            amplitudes[lbl] = width.value_mev_sqrt
            numerator += width.value_mev_sqrt^2 * slope
        else
            p_c = _penetrability(lvl, ch, rxn)
            rat = abs(width.value_kev) * KEV_TO_MEV / (2.0 * p_c)
            ratios[lbl] = rat
            denominator -= rat * slope
        end
    end
    if !isempty(ratios) && denominator <= 0.0
        throw(
            ArgumentError(
                "no observed amplitudes give the widths of level at $(lvl.energy_mev) MeV: widths are too large for shift slopes"
            )
        )
    end
    for (lbl, rat) in ratios
        signed = (lvl.widths[lbl]::Gamma).value_kev
        amplitudes[lbl] = copysign(sqrt(rat * numerator / denominator), signed)
    end
    return amplitudes
end

function _resolve_width(
        width::Width,
        lvl::Level,
        ch::ReactionChannel,
        pair_spec::ParticlePairSpec,
        separation_energy_mev::Float64,
        radius_fm::Float64,
    )
    if width isa Amplitude
        return width.value_mev_sqrt
    end
    ecm = lvl.energy_mev - separation_energy_mev
    if ecm <= 0.0
        throw(
            ArgumentError(
                "Gamma width given for level at $(lvl.energy_mev) MeV, channel $(repr(ch.label)), which is at or below threshold; use an Amplitude"
            )
        )
    end
    p_c, _ = _open_channel_p_and_s(pair_spec, ecm, radius_fm, ch.ell)
    gamma_mev = width.value_kev * KEV_TO_MEV
    return copysign(sqrt(abs(gamma_mev) / (2.0 * p_c)), gamma_mev)
end

function _amplitude_bound(lvl::Level, ch::ReactionChannel, rxn::Reaction)
    if lvl.width_max === nothing || !haskey(lvl.width_max, ch.label)
        return Inf
    end
    bound = lvl.width_max[ch.label]
    if bound isa Amplitude
        return abs(bound.value_mev_sqrt)
    end
    if rxn.parameters === :observed
        rat = abs(bound.value_kev) * KEV_TO_MEV / (2.0 * _penetrability(lvl, ch, rxn))
        shift, slope = shift_and_slope(rxn, ch, lvl.energy_mev)
        slope += _background_r1_slope_term(rxn, lvl, ch, shift)
        rest = 1.0 - rat * slope
        return rest > 0.0 ? sqrt(rat / rest) : Inf
    end
    return abs(
        _resolve_width(
            bound,
            lvl,
            ch,
            _channel_frame_spec(ch.pair),
            effective_separation_energy(ch.pair, rxn),
            effective_channel_radius(ch.pair, rxn),
        )
    )
end

# --- Compiled metadata structures ------------------------------------------

"""Row-major upper-triangular index pairs `(r, c)` with `1 <= r <= c <= n`."""
function triu_indices(n::Int)
    rows = Int[]
    cols = Int[]
    sizehint!(rows, n * (n + 1) ÷ 2)
    sizehint!(cols, n * (n + 1) ÷ 2)
    for r in 1:n, c in r:n
        push!(rows, r)
        push!(cols, c)
    end
    return rows, cols
end

"""Compiled kinematics for one particle pair."""
struct PairSpec
    charge_product::Int
    reduced_mass_mev::Float64
    twice_spin_proj::Int
    twice_spin_target::Int
    channel_radius_fm::Float64
    separation_energy_mev::Float64
end

"""Static metadata and bounds for one `J^pi` sector."""
struct SectorSpec
    twice_j::Int
    parity::Int
    ells::Vector{Int}
    twice_channel_spins::Vector{Int}
    boundary_conditions::Vector{Float64}
    pair_indices::Vector{Int}
    kinds::Vector{Symbol}
    free_energies::Vector{Bool}
    energy_bounds::Vector{Tuple{Float64, Float64}}
    free_amplitudes::Matrix{Bool}     # (n_ch, n_lvl)
    amplitude_max::Matrix{Float64}   # (n_ch, n_lvl)
    observed::Bool
    level_shifts::Matrix{Float64}    # (n_ch, n_lvl) or empty
    level_slopes::Matrix{Float64}    # (n_ch, n_lvl) or empty
    channel_labels::Vector{String}
    has_background::Bool
    has_background_slope::Bool
    background_reference_mev::Float64
    free_r0_triu::Vector{Bool}
    r0_max_triu::Vector{Float64}
    free_r1_diag::Vector{Bool}
    r1_max_diag::Vector{Float64}
    background_min_width_mev::Union{Nothing, Float64}
end

"""One `(channel_in, channel_out)` transition within one `J^pi` sector (1-based indices)."""
struct Transition
    sector_index::Int
    twice_j::Int
    channel_in_index::Int
    channel_out_index::Int
    ell_in::Int
    ell_out::Int
    twice_channel_spin_in::Int
    twice_channel_spin_out::Int
    pair_index_in::Int
    pair_index_out::Int
    stat_weight::Float64
    is_elastic::Bool
end

"""One Blatt-Biedenharn `B_L` Legendre interference entry (1-based transition indices)."""
struct RouteBCoeff
    l_rank::Int
    transition_index_1::Int
    transition_index_2::Int
    coefficient::Float64
    pair_index_out::Int
end

"""Coulomb expansion arrays for one particle pair."""
const CoulombExpansionSpec = CoulombExpansion

"""Frozen setup-time problem specification."""
struct ProblemSpec
    pairs::Vector{PairSpec}
    sectors::Vector{SectorSpec}
    transitions::Vector{Transition}
    route_b_coefficients::Vector{RouteBCoeff}
    max_l_rank::Int
    ell_min::Int
    coulomb_expansions::Vector{CoulombExpansionSpec}
    level_expansions::Vector{Union{Nothing, CoulombExpansionSpec}}
end

_primal_float(x::Float64) = x
_primal_float(x::Real) = Float64(x)
_primal_float(x::ForwardDiff.Dual) = _primal_float(ForwardDiff.value(x))
_primal_float(z::Complex) = ComplexF64(_primal_float(real(z)), _primal_float(imag(z)))

"""Dynamic parameter arrays for one `J^pi` sector."""
struct SectorParams{T <: Number}
    energies_mev::Vector{T}
    gammas::Matrix{T}
    r0_triu::Vector{T}
    r1_diag::Vector{T}
    observed::Bool
end

function SectorParams(
        energies_mev::AbstractVector,
        gammas::AbstractMatrix,
        r0_triu::AbstractVector,
        r1_diag::AbstractVector,
        observed::Bool,
    )
    T = float(promote_type(eltype(energies_mev), eltype(gammas), eltype(r0_triu), eltype(r1_diag)))
    return SectorParams{T}(
        convert(Vector{T}, collect(energies_mev)),
        convert(Matrix{T}, collect(gammas)),
        convert(Vector{T}, collect(r0_triu)),
        convert(Vector{T}, collect(r1_diag)),
        observed,
    )
end

"""Complete dynamic parameter tree across all `J^pi` sectors."""
struct Params{T <: Number}
    sectors::Vector{SectorParams{T}}
end

function Params(sectors::AbstractVector{<:SectorParams})
    isempty(sectors) && return Params{Float64}(SectorParams{Float64}[])
    T = mapreduce(s -> eltype(s.energies_mev), promote_type, sectors)
    promoted = SectorParams{T}[
        SectorParams{T}(s.energies_mev, s.gammas, s.r0_triu, s.r1_diag, s.observed)
            for s in sectors
    ]
    return Params{T}(promoted)
end

function _primal_params(params::Params{Float64})
    return params
end

function _primal_params(params::Params{T}) where {T <: Number}
    out = Vector{SectorParams{Float64}}(undef, length(params.sectors))
    for (i, s) in enumerate(params.sectors)
        out[i] = SectorParams{Float64}(
            Float64[_primal_float(v) for v in s.energies_mev],
            Float64[_primal_float(v) for v in s.gammas],
            Float64[_primal_float(v) for v in s.r0_triu],
            Float64[_primal_float(v) for v in s.r1_diag],
            s.observed,
        )
    end
    return Params{Float64}(out)
end

"""Static smoothness penalty specification for one sector."""
struct SectorSmoothnessSpec
    sector_index::Int
    r_soft::Float64
    r_hard::Float64
    r_wall::Float64
    phase_step_max::Float64
    channel_indices::Vector{Int}
end

"""Precomputed `(energies_ex_mev, l_minus_b, dl_de)` grid for one sector."""
struct SectorSmoothnessArrays
    energies_ex_mev::Vector{Float64}
    l_minus_b::Matrix{ComplexF64}
    dl_de::Matrix{ComplexF64}
end

function _build_transitions(rxn::Reaction, sectors::Vector{Sector})
    pairs = reaction_pairs(rxn)
    pair_index = Dict(p => i for (i, p) in enumerate(pairs))

    ent_ps = to_spec(entrance_pair(rxn))
    norm_factor = Float64((ent_ps.projectile.twice_spin + 1) * (ent_ps.target.twice_spin + 1))

    transitions = Transition[]
    for (sec_idx, sec) in enumerate(sectors)
        stat_weight = (sec.jpi.twice_j + 1) / norm_factor
        for (i, ch_in) in enumerate(sec.channels), (j, ch_out) in enumerate(sec.channels)
            push!(
                transitions,
                Transition(
                    sec_idx,
                    sec.jpi.twice_j,
                    i,
                    j,
                    ch_in.ell,
                    ch_out.ell,
                    twice_channel_spin(ch_in),
                    twice_channel_spin(ch_out),
                    pair_index[ch_in.pair],
                    pair_index[ch_out.pair],
                    stat_weight,
                    i == j,
                ),
            )
        end
    end

    max_l_rank = isempty(transitions) ? 0 : maximum(t.ell_in + t.ell_out for t in transitions)
    route_b = RouteBCoeff[]
    for l_rank in 0:max_l_rank
        for (idx1, t1) in enumerate(transitions)
            t1.pair_index_in == 1 || continue
            for (idx2, t2) in enumerate(transitions)
                t2.pair_index_in == 1 || continue
                t1.pair_index_out == t2.pair_index_out || continue
                t1.twice_channel_spin_in == t2.twice_channel_spin_in || continue
                t1.twice_channel_spin_out == t2.twice_channel_spin_out || continue

                s_in = t1.twice_channel_spin_in
                s_out = t1.twice_channel_spin_out
                z_in = huby_z_bar_exact(t1.ell_in, t1.twice_j, t2.ell_in, t2.twice_j, s_in, l_rank)
                z_in == 0.0 && continue
                z_out = huby_z_bar_exact(t1.ell_out, t1.twice_j, t2.ell_out, t2.twice_j, s_out, l_rank)
                z_out == 0.0 && continue

                spin_phase = iseven((s_in - s_out) ÷ 2) ? 1.0 : -1.0
                coeff = 0.25 * spin_phase * z_in * z_out
                push!(route_b, RouteBCoeff(l_rank, idx1, idx2, coeff, t1.pair_index_out))
            end
        end
    end
    return transitions, route_b, max_l_rank
end

const _EXPANSION_CACHE = Dict{Tuple{Int, Float64, Float64, Float64, Float64, Int, Float64}, CoulombExpansion}()

function _cached_expansion(
        charge_product::Int,
        reduced_mass_mev::Float64,
        radius_fm::Float64,
        lo::Float64,
        hi::Float64,
        n_ell::Int,
        tolerance::Float64,
    )
    key = (charge_product, reduced_mass_mev, radius_fm, lo, hi, n_ell, tolerance)
    if !haskey(_EXPANSION_CACHE, key)
        if length(_EXPANSION_CACHE) >= 256
            empty!(_EXPANSION_CACHE)
        end
        _EXPANSION_CACHE[key] = build_coulomb_expansion(
            charge_product, reduced_mass_mev, radius_fm, (lo, hi), n_ell; tolerance = tolerance
        )
    end
    return _EXPANSION_CACHE[key]
end

"""
    compile_structure(rxn::Reaction) -> (ProblemSpec, Params)

Compile structural metadata, parameters, coupling tables, and level-shift
expansions for `rxn`, leaving dataset `coulomb_expansions` empty.
"""
function compile_structure(rxn::Reaction)
    if isempty(rxn.levels) && isempty(rxn.backgrounds)
        throw(
            ArgumentError(
                "the reaction has no levels or backgrounds, so it has no scattering to compute"
            )
        )
    end

    pairs = reaction_pairs(rxn)
    pair_index = Dict(p => idx for (idx, p) in enumerate(pairs))
    sectors = reaction_sectors(rxn)
    observed = rxn.parameters === :observed
    reach = Dict{Int, Tuple{Float64, Float64, Int}}()

    sector_specs = SectorSpec[]
    sector_params = SectorParams{Float64}[]

    for sector in sectors
        n_ch = length(sector.channels)
        n_lvl = length(sector.levels)
        bcs = Float64[]
        p_indices = Int[]
        for ch in sector.channels
            push!(p_indices, pair_index[ch.pair])
            push!(bcs, _derive_boundary_condition(rxn, ch, sector))
        end

        gammas = zeros(Float64, n_ch, n_lvl)
        amp_max = Matrix{Float64}(undef, n_ch, n_lvl)
        free_amps = Matrix{Bool}(undef, n_ch, n_lvl)
        for (c_idx, ch) in enumerate(sector.channels), (l_idx, lvl) in enumerate(sector.levels)
            amp_max[c_idx, l_idx] = _amplitude_bound(lvl, ch, rxn)
            free_amps[c_idx, l_idx] = haskey(lvl.widths, ch.label) && !is_fixed(lvl, ch.label)
        end

        e_bounds = [
            lvl.energy_range === nothing ? (-Inf, Inf) : lvl.energy_range
                for lvl in sector.levels
        ]

        for (l_idx, lvl) in enumerate(sector.levels)
            named = observed ? observed_amplitudes(lvl, rxn) : Dict{String, Float64}()
            for (c_idx, ch) in enumerate(sector.channels)
                haskey(lvl.widths, ch.label) || continue
                if observed
                    gammas[c_idx, l_idx] = named[ch.label]
                else
                    gammas[c_idx, l_idx] = _resolve_width(
                        lvl.widths[ch.label],
                        lvl,
                        ch,
                        _channel_frame_spec(ch.pair),
                        effective_separation_energy(ch.pair, rxn),
                        effective_channel_radius(ch.pair, rxn),
                    )
                end
            end
        end

        lvl_shifts = zeros(Float64, 0, 0)
        lvl_slopes = zeros(Float64, 0, 0)
        if observed
            lvl_shifts = Matrix{Float64}(undef, n_ch, n_lvl)
            lvl_slopes = Matrix{Float64}(undef, n_ch, n_lvl)
            for (c_idx, ch) in enumerate(sector.channels), (l_idx, lvl) in enumerate(sector.levels)
                s_val, sl_val = shift_and_slope(rxn, ch, lvl.energy_mev)
                lvl_shifts[c_idx, l_idx] = s_val
                lvl_slopes[c_idx, l_idx] = sl_val
            end
            for (l_idx, lvl) in enumerate(sector.levels)
                is_fixed(lvl, "energy") && continue
                if lvl.energy_range === nothing
                    e_bounds[l_idx] = (
                        lvl.energy_mev - OBSERVED_ENERGY_REACH_MEV,
                        lvl.energy_mev + OBSERVED_ENERGY_REACH_MEV,
                    )
                end
                lo_e, hi_e = e_bounds[l_idx]
                for ch in sector.channels
                    p_idx = pair_index[ch.pair]
                    old = get(reach, p_idx, (lo_e, hi_e, 0))
                    reach[p_idx] = (min(old[1], lo_e), max(old[2], hi_e), max(old[3], ch.ell + 1))
                end
            end
        end

        has_bg = sector.background !== nothing
        has_slope = has_bg && sector.background.r1 !== nothing
        bg_ref = has_bg ? sector.background.reference_energy_mev : 0.0
        r0_triu_list = Float64[]
        free_r0_list = Bool[]
        r0_max_list = Float64[]
        r1_diag_list = Float64[]
        free_r1_list = Bool[]
        r1_max_list = Float64[]

        if has_bg
            bg = sector.background::Background
            bg_pos = Dict(lbl => i for (i, lbl) in enumerate(bg.channels))
            rows, cols = triu_indices(n_ch)
            for (r, c) in zip(rows, cols)
                lbl_r = sector.channels[r].label
                lbl_c = sector.channels[c].label
                if haskey(bg_pos, lbl_r) && haskey(bg_pos, lbl_c)
                    ir, ic = bg_pos[lbl_r], bg_pos[lbl_c]
                    push!(r0_triu_list, bg.r0[ir, ic])
                    push!(free_r0_list, !bg.fixed)
                    push!(r0_max_list, bg.r0_max === nothing ? Inf : bg.r0_max[ir, ic])
                else
                    push!(r0_triu_list, 0.0)
                    push!(free_r0_list, false)
                    push!(r0_max_list, Inf)
                end
            end
            if bg.r1 !== nothing
                for ch in sector.channels
                    if haskey(bg_pos, ch.label)
                        ic = bg_pos[ch.label]
                        push!(r1_diag_list, bg.r1[ic])
                        push!(free_r1_list, !bg.fixed)
                        push!(r1_max_list, bg.r1_max === nothing ? Inf : bg.r1_max[ic])
                    else
                        push!(r1_diag_list, 0.0)
                        push!(free_r1_list, false)
                        push!(r1_max_list, Inf)
                    end
                end
            end
        end

        push!(
            sector_specs,
            SectorSpec(
                sector.jpi.twice_j,
                Int(sector.jpi.parity),
                [ch.ell for ch in sector.channels],
                [twice_channel_spin(ch) for ch in sector.channels],
                bcs,
                p_indices,
                [lvl.kind for lvl in sector.levels],
                [!is_fixed(lvl, "energy") for lvl in sector.levels],
                e_bounds,
                free_amps,
                amp_max,
                observed,
                lvl_shifts,
                lvl_slopes,
                [ch.label for ch in sector.channels],
                has_bg,
                has_slope,
                bg_ref,
                free_r0_list,
                r0_max_list,
                free_r1_list,
                r1_max_list,
                has_bg ? sector.background.min_width_mev : nothing,
            ),
        )
        push!(
            sector_params,
            SectorParams(
                Float64[lvl.energy_mev for lvl in sector.levels],
                gammas,
                r0_triu_list,
                r1_diag_list,
                observed,
            ),
        )
    end

    transitions, route_b, max_l_rank = _build_transitions(rxn, sectors)

    pair_specs = PairSpec[]
    for pair in pairs
        ps = to_spec(pair)
        push!(
            pair_specs,
            PairSpec(
                ps.projectile.charge_number * ps.target.charge_number,
                reduced_mass_mev_c2(ps),
                ps.projectile.twice_spin,
                ps.target.twice_spin,
                effective_channel_radius(pair, rxn),
                effective_separation_energy(pair, rxn),
            ),
        )
    end

    level_expansions = Union{Nothing, CoulombExpansionSpec}[nothing for _ in pairs]
    for (p_idx, (lo_e, hi_e, n_ell)) in reach
        kin = pair_specs[p_idx]
        level_expansions[p_idx] = _cached_expansion(
            kin.charge_product,
            kin.reduced_mass_mev,
            kin.channel_radius_fm,
            lo_e - kin.separation_energy_mev,
            hi_e - kin.separation_energy_mev,
            n_ell,
            DEFAULT_TOLERANCE,
        )
    end

    spec = ProblemSpec(
        pair_specs,
        sector_specs,
        transitions,
        route_b,
        max_l_rank,
        0,
        CoulombExpansionSpec[],
        level_expansions,
    )
    return spec, Params(sector_params)
end

"""
    default_energy_range(rxn::Reaction) -> (Float64, Float64)

Compute an entrance-pair centre-of-mass energy range in MeV from the reaction levels.
"""
function default_energy_range(rxn::Reaction)
    ent_sep = effective_separation_energy(reaction_pairs(rxn)[1], rxn)
    positive = Float64[]
    for lvl in rxn.levels
        for ch in rxn.channels
            if haskey(lvl.widths, ch.label) &&
                    lvl.energy_mev - effective_separation_energy(ch.pair, rxn) > 0.0
                e_cm = lvl.energy_mev - ent_sep
                e_cm > 0.0 && push!(positive, e_cm)
            end
        end
    end
    if isempty(positive) && !isempty(rxn.backgrounds)
        for bg in rxn.backgrounds
            e_cm = bg.reference_energy_mev - ent_sep
            e_cm > 0.0 && push!(positive, e_cm)
        end
    end
    hi = isempty(positive) ? 5.0 : max(maximum(positive) * 1.25, 1.0)
    return (min(0.05, hi / 100.0), hi)
end

"""
    with_coulomb_expansions(spec::ProblemSpec, energy_range_mev; tolerance=DEFAULT_TOLERANCE) -> ProblemSpec

Return `spec` populated with Coulomb expansions over `energy_range_mev` (entrance c.m. MeV).
"""
function with_coulomb_expansions(
        spec::ProblemSpec,
        energy_range_mev::Tuple{Real, Real};
        tolerance::Real = DEFAULT_TOLERANCE,
    )
    lo, hi = Float64(energy_range_mev[1]), Float64(energy_range_mev[2])
    (0.0 < lo < hi) || throw(
        ArgumentError(
            "energy_range_mev must be increasing and above the entrance threshold, got $(energy_range_mev)"
        )
    )
    tol = Float64(tolerance)
    n_ell_by_pair = ones(Int, length(spec.pairs))
    for sector in spec.sectors
        for (p_idx, ell) in zip(sector.pair_indices, sector.ells)
            n_ell_by_pair[p_idx] = max(n_ell_by_pair[p_idx], ell + 1)
        end
    end
    ent_sep = spec.pairs[1].separation_energy_mev
    expansions = CoulombExpansionSpec[]
    for (pair, n_ell) in zip(spec.pairs, n_ell_by_pair)
        shift = ent_sep - pair.separation_energy_mev
        push!(
            expansions,
            _cached_expansion(
                pair.charge_product,
                pair.reduced_mass_mev,
                pair.channel_radius_fm,
                lo + shift,
                hi + shift,
                n_ell,
                tol,
            ),
        )
    end
    return ProblemSpec(
        spec.pairs,
        spec.sectors,
        spec.transitions,
        spec.route_b_coefficients,
        spec.max_l_rank,
        spec.ell_min,
        expansions,
        spec.level_expansions,
    )
end

"""
    compile_reaction(rxn::Reaction; energy_range_mev=nothing, coulomb_tolerance=DEFAULT_TOLERANCE) -> (ProblemSpec, Params)

Compile `rxn` into `(ProblemSpec, Params)` with Coulomb expansions.
"""
function compile_reaction(
        rxn::Reaction;
        energy_range_mev::Union{Nothing, Tuple{Real, Real}} = nothing,
        coulomb_tolerance::Real = DEFAULT_TOLERANCE,
    )
    spec, params = compile_structure(rxn)
    er = energy_range_mev === nothing ? default_energy_range(rxn) : energy_range_mev
    return with_coulomb_expansions(spec, er; tolerance = coulomb_tolerance), params
end

function _channel_l_and_slope(
        pair_spec::ParticlePairSpec,
        ecm::Float64,
        radius_fm::Float64,
        ell::Int;
        step::Float64 = SLOPE_STEP_MEV,
    )
    function eval_l(e::Float64)
        if e > 0.0
            p, s = _open_channel_p_and_s(pair_spec, e, radius_fm, ell)
            return ComplexF64(s, p)
        end
        return ComplexF64(_closed_channel_s(pair_spec, min(e, -1.0e-9), radius_fm, ell), 0.0)
    end

    val = eval_l(ecm)
    slope = if abs(ecm) < 5.0 * step
        if ecm >= 0.0
            e1 = max(ecm, 1.0e-9) + step
            e2 = max(ecm, 1.0e-9) + 2.0 * step
            (eval_l(e2) - eval_l(e1)) / step
        else
            e1 = min(ecm, -1.0e-9) - 2.0 * step
            e2 = min(ecm, -1.0e-9) - step
            (eval_l(e2) - eval_l(e1)) / step
        end
    else
        (eval_l(ecm + step) - eval_l(ecm - step)) / (2.0 * step)
    end
    return val, slope
end

"""
    build_background_smoothness(rxn::Reaction, spec::ProblemSpec, window_cm_mev; margin=0.10, soft_fraction=0.65, wall_factor=1.5, phase_step_max=1.2)

Precompute real-axis `(L(E) - B, dL/dE)` smoothness grids for every active
smooth background sector.
"""
function build_background_smoothness(
        rxn::Reaction,
        spec::ProblemSpec,
        window_cm_mev::Tuple{Real, Real};
        margin::Real = 0.1,
        soft_fraction::Real = 0.65,
        wall_factor::Real = 1.5,
        phase_step_max::Real = 1.2,
    )
    lo = Float64(window_cm_mev[1])
    hi = Float64(window_cm_mev[2])
    span = hi - lo
    g_lo, g_hi = if span <= 0.0
        pad = 0.05 * max(lo, 0.1)
        max(0.5 * lo, lo - pad), hi + pad
    else
        max(0.5 * lo, lo - Float64(margin) * span), hi + Float64(margin) * span
    end
    grid_span = max(g_hi - g_lo, 1.0e-3)
    sep0 = effective_separation_energy(reaction_pairs(rxn)[1], rxn)

    specs_out = SectorSmoothnessSpec[]
    arrays_out = SectorSmoothnessArrays[]
    for (s_idx, (sector, sector_spec)) in enumerate(zip(reaction_sectors(rxn), spec.sectors))
        gamma_min = sector_spec.background_min_width_mev
        if !sector_spec.has_background ||
                gamma_min === nothing ||
                !(any(sector_spec.free_r0_triu) || any(sector_spec.free_r1_diag))
            continue
        end
        n_grid = max(25, min(101, ceil(Int, 4.0 * grid_span / gamma_min) + 1))
        e_ex = collect(range(g_lo + sep0, g_hi + sep0; length = n_grid))
        bg = sector.background::Background
        bg_labels = Set(bg.channels)
        ch_indices = [i for (i, ch) in enumerate(sector.channels) if ch.label in bg_labels]
        n_bg = length(ch_indices)

        l_minus_b = Matrix{ComplexF64}(undef, n_grid, n_bg)
        dl_de = Matrix{ComplexF64}(undef, n_grid, n_bg)
        for (bg_idx, ch_idx) in enumerate(ch_indices)
            ch = sector.channels[ch_idx]
            b_c = sector_spec.boundary_conditions[ch_idx]
            ps = _channel_frame_spec(ch.pair)
            sep = effective_separation_energy(ch.pair, rxn)
            rad = effective_channel_radius(ch.pair, rxn)
            for (k, ex) in enumerate(e_ex)
                lv, dlv = _channel_l_and_slope(ps, ex - sep, rad, ch.ell)
                l_minus_b[k, bg_idx] = lv - b_c
                dl_de[k, bg_idx] = dlv
            end
        end

        r_hard = 2.0 / gamma_min
        push!(
            specs_out,
            SectorSmoothnessSpec(
                s_idx,
                Float64(soft_fraction) * r_hard,
                r_hard,
                Float64(wall_factor) * r_hard,
                Float64(phase_step_max),
                ch_indices,
            ),
        )
        push!(arrays_out, SectorSmoothnessArrays(e_ex, l_minus_b, dl_de))
    end
    return specs_out, arrays_out
end
